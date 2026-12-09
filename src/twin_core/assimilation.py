"""
assimilation.py
---------------
Per-cell Kalman filtering that keeps the twin consistent with observations.

Each grid cell and layer is treated as an independent scalar state:

    predict:   P <- P + Q                       (model uncertainty grows daily)
    update:    K  = P / (P + R)
               x <- x + K (z - x)
               P <- (1 - K) P

``Q`` is the per-day process noise of the agronomic simulator and ``R`` the
observation noise of a sensor. A point observation (phone RGB scout, drone
camera footprint) also updates nearby cells, with ``R`` inflated by distance,
so a single reading informs its neighbourhood without overriding it.

Layers are linked through the crop model (a drying root zone lowers NDVI).
ensemble.py adds those cross-layer links on top of this filter, so an NDVI
reading also corrects moisture, nitrogen, fungus and the soil's leakiness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from src.twin_core.field_state import LAYER_BOUNDS, LAYERS, FieldState

# Per-day growth of variance in each layer when the model runs unobserved.
# Tuned with the OSSE (3 seeds x 21 days, drone pass every 3 days, survey
# every 7) so that normalised squared errors average ~1 and the twin's 95%
# intervals contain the hidden truth 95-97% of the time. This is
# self-consistency inside the simulation; re-tune on real residuals.
# Stress is diagnostic (derived from NDVI and fungus), its entry is unused.
PROCESS_NOISE_PER_DAY: Dict[str, float] = {
    "ndvi": 7.8e-05,
    "stress": 7.8e-05,
    "moisture": 4.0e-04,
    "nitrogen": 4.2e-05,
    "fungus": 3.0e-04,
}

# Observation error variance per sensor source and layer. These must match
# the sensors' real error: drone_rgb matches the simulated camera in
# virtual_field.py (stress sd 0.06, disease-coverage sd 0.08). For real
# sensors, estimate them from ground-truth plots.
SENSOR_NOISE: Dict[str, Dict[str, float]] = {
    "multispectral": {"ndvi": 0.0009, "stress": 0.0025, "moisture": 0.01, "nitrogen": 0.01},
    "phone_rgb": {"stress": 0.01, "ndvi": 0.01, "fungus": 0.012},
    "drone_rgb": {"stress": 0.0036, "ndvi": 0.006, "fungus": 0.0064},
    "soil_probe": {"moisture": 0.0025, "nitrogen": 0.004},
    "ue5": {"ndvi": 0.004, "stress": 0.004, "moisture": 0.01},
}
DEFAULT_OBS_VAR = 0.01

# Spatial correlation length (m) of each layer's error, for spreading a
# partial-coverage observation into the unobserved cells next to it. Layers
# not listed are not spread. In the OSSE (research/11_validate_spatial_spread.py,
# west half observed, error on the 15 m band east of it) NDVI improved by ~1.6 %
# at L = 10 m, while moisture got worse at every L from 5 to 25 m (its errors
# come from local leaky patches, not smooth trends), so moisture is left out.
# Re-fit on the variogram of real innovations before adding layers.
CORR_LENGTH_M: Dict[str, float] = {"ndvi": 10.0}
RHO_MIN = 0.05           # correlation below which an unobserved cell is left alone

# Innovations beyond this many standard deviations trigger adaptive inflation.
INFLATION_SIGMA = 3.0


@dataclass
class AssimilationResult:
    layer: str
    cells_updated: int
    mean_innovation: float      # average (z - x) before the update
    mean_gain: float            # average Kalman gain applied
    variance_before: float
    variance_after: float
    # Per-cell details for the cross-layer update (twin.py / ensemble.py).
    detail: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)
    cross: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, float]:
        return {
            "layer": self.layer,
            "cells_updated": self.cells_updated,
            "mean_innovation": round(self.mean_innovation, 5),
            "mean_gain": round(self.mean_gain, 5),
            "variance_before": round(self.variance_before, 6),
            "variance_after": round(self.variance_after, 6),
            **({"cross_layer": {k: round(v, 5) for k, v in self.cross.items()}} if self.cross else {}),
        }


def observation_variance(source: str, layer: str, override: Optional[float] = None) -> float:
    if override is not None:
        return float(override)
    return SENSOR_NOISE.get(source, {}).get(layer, DEFAULT_OBS_VAR)


def inflate_process_noise(state: FieldState, days: float = 1.0) -> None:
    """Prediction step for the covariance: uncertainty grows while unobserved."""
    for name in LAYERS:
        state.var[name] += np.float32(PROCESS_NOISE_PER_DAY[name] * days)
    state.clip()


def kalman_update(
    state: FieldState,
    layer: str,
    z: np.ndarray,
    r: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> AssimilationResult:
    """
    Scalar Kalman update of ``layer`` with observation ``z`` and variance ``r``
    (both broadcastable to the grid). Cells where ``mask`` is False, ``z`` is NaN
    or ``r`` is not finite are left untouched.
    """
    if layer not in state.mean:
        raise KeyError(f"Unknown layer '{layer}'. Expected one of {LAYERS}.")
    x = state.mean[layer]
    p = state.var[layer]
    z = np.broadcast_to(np.asarray(z, dtype=np.float32), x.shape)
    r = np.broadcast_to(np.asarray(r, dtype=np.float32), x.shape)

    valid = np.isfinite(z) & np.isfinite(r) & (r > 0)
    if mask is not None:
        valid &= mask.astype(bool)
    n = int(valid.sum())
    if n == 0:
        return AssimilationResult(layer, 0, 0.0, 0.0, float(p.mean()), float(p.mean()))

    p_before = float(p[valid].mean())
    innovation = z[valid] - x[valid]
    # Adaptive inflation: an innovation far outside the predicted spread
    # (> INFLATION_SIGMA * sqrt(P + R)) means the model missed something
    # (e.g. an unseen outbreak). Raise P to the variance the innovation
    # implies so the surprise is absorbed now instead of over many visits.
    p_valid = p[valid]
    surprise = innovation ** 2 > (INFLATION_SIGMA ** 2) * (p_valid + r[valid])
    if np.any(surprise):
        p_valid = np.where(surprise, np.maximum(p_valid, innovation ** 2 - r[valid]), p_valid)
        p[valid] = p_valid
    gain = p_valid / (p_valid + r[valid])
    detail = {"valid": valid.copy(), "innovation": innovation.astype(np.float64),
              "p_obs": p_valid.astype(np.float64), "r": r[valid].astype(np.float64)}

    x[valid] = x[valid] + gain * innovation
    p[valid] = (1.0 - gain) * p[valid]
    lo, hi = LAYER_BOUNDS[layer]
    np.clip(x, lo, hi, out=x)
    np.clip(p, 1e-6, 1.0, out=p)

    return AssimilationResult(
        layer=layer,
        cells_updated=n,
        mean_innovation=float(innovation.mean()),
        mean_gain=float(gain.mean()),
        variance_before=p_before,
        variance_after=float(p[valid].mean()),
        detail=detail,
    )


def assimilate_grid(
    state: FieldState,
    layer: str,
    observed: np.ndarray,
    source: str = "multispectral",
    obs_var: Optional[float] = None,
) -> AssimilationResult:
    """
    Assimilate a full raster observation. If its shape differs from the twin
    grid it is area-resampled (nearest for upsampling) onto the grid first.
    NaN pixels are treated as missing.
    """
    observed = np.asarray(observed, dtype=np.float32)
    if observed.shape != state.grid.shape:
        observed = _resample_to(observed, state.grid.shape)
    r = observation_variance(source, layer, obs_var)
    result = kalman_update(state, layer, observed, np.float32(r))
    spread_to_unobserved(state, layer, result)
    return result


def spread_to_unobserved(state: FieldState, layer: str, result: "AssimilationResult",
                         length_m: Optional[float] = None) -> int:
    """
    Localised update of the cells an observation did not cover (cloud, a
    partial flight, the edge of a satellite scene).

    The background error is taken as spatially correlated with an isotropic
    Gaussian correlation rho(d) = exp(-d^2 / 2L^2) (L = ``CORR_LENGTH_M``). For
    an unobserved cell u, the nearby observed cells' increments K*d are
    averaged with the same Gaussian weights (normalised convolution), and u
    receives rho_u times that average, scaled to its own spread:

        x_u += rho_u * sqrt(P_u / P_o) * <K d>      P_u *= 1 - rho_u^2 <K>

    with rho_u the correlation to the nearest observed cell and P_o the
    observed cells' prior variance. This is optimal interpolation with
    Gaspari-Cohn-like localisation, simplified to stay O(grid) per update.
    Returns the number of cells updated.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    det = result.detail
    if not det or result.cells_updated == 0:
        return 0
    valid = det["valid"]
    if valid.all():
        return 0
    L = float(length_m or CORR_LENGTH_M.get(layer, 0.0))
    if L <= 0:
        return 0
    cell = state.grid.cell_size_m
    sigma = L / cell
    p_obs = np.zeros(valid.shape)
    p_obs[valid] = det["p_obs"]
    gain = np.zeros(valid.shape)
    gain[valid] = det["p_obs"] / (det["p_obs"] + det["r"])
    inc = np.zeros(valid.shape)
    inc[valid] = gain[valid] * det["innovation"]
    w = gaussian_filter(valid.astype(np.float64), sigma, mode="constant")
    ok = (~valid) & (w > 1e-9)
    if not ok.any():
        return 0
    mean_inc = np.zeros(valid.shape)
    mean_k = np.zeros(valid.shape)
    mean_p = np.zeros(valid.shape)
    mean_inc[ok] = (gaussian_filter(inc, sigma, mode="constant")[ok] / w[ok])
    mean_k[ok] = (gaussian_filter(gain, sigma, mode="constant")[ok] / w[ok])
    mean_p[ok] = (gaussian_filter(p_obs, sigma, mode="constant")[ok] / w[ok])
    d = distance_transform_edt(~valid) * cell
    rho = np.exp(-d ** 2 / (2 * L * L))
    ok &= rho > RHO_MIN
    if not ok.any():
        return 0
    x, p = state.mean[layer], state.var[layer]
    scale = np.sqrt(p[ok] / np.maximum(mean_p[ok], 1e-9))
    x[ok] = x[ok] + (rho[ok] * np.clip(scale, 0.0, 3.0) * mean_inc[ok]).astype(np.float32)
    p[ok] = (p[ok] * (1.0 - rho[ok] ** 2 * mean_k[ok])).astype(np.float32)
    lo, hi = LAYER_BOUNDS[layer]
    np.clip(x, lo, hi, out=x)
    np.clip(p, 1e-6, 1.0, out=p)
    result.cross["spread_cells"] = float(ok.sum())
    return int(ok.sum())


def assimilate_point(
    state: FieldState,
    layer: str,
    value: float,
    lat: float,
    lon: float,
    source: str = "phone_rgb",
    obs_var: Optional[float] = None,
    footprint_m: float = 3.0,
    influence_radius_m: float = 8.0,
) -> AssimilationResult:
    """
    Assimilate one geotagged reading. Cells within ``footprint_m`` get the
    nominal observation variance; beyond that it grows quadratically with
    distance and cells past ``influence_radius_m`` are not touched.
    """
    r0 = observation_variance(source, layer, obs_var)
    dist = state.grid.cell_distances_m(lat, lon)
    excess = np.clip(dist - footprint_m, 0.0, None)
    scale = max(influence_radius_m - footprint_m, 1e-6)
    r = r0 * (1.0 + 9.0 * (excess / scale) ** 2)
    mask = dist <= influence_radius_m
    return kalman_update(state, layer, np.float32(value), r.astype(np.float32), mask=mask)


def _resample_to(arr: np.ndarray, shape) -> np.ndarray:
    rows, cols = shape
    h, w = arr.shape
    r_idx = np.arange(h) * rows // h
    c_idx = np.arange(w) * cols // w
    total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.float64)
    finite = np.isfinite(arr)
    np.add.at(total, (r_idx[:, None], c_idx[None, :]), np.where(finite, arr, 0.0))
    np.add.at(count, (r_idx[:, None], c_idx[None, :]), finite.astype(np.float64))
    out = np.full(shape, np.nan, dtype=np.float32)
    has = count > 0
    out[has] = (total[has] / count[has]).astype(np.float32)
    # Upsampling: fill target cells that received no source pixel.
    empty = ~has
    if np.any(empty):
        rr, cc = np.nonzero(empty)
        out[rr, cc] = arr[rr * h // rows, cc * w // cols]
    return out
