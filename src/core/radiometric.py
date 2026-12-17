"""
Radiometric calibration: turn image values into true surface reflectance.

Empirical line method. Each calibration target (a reflectance panel, or a
dark and a bright tarp) has a known reflectance per band; its mean image value
gives one point of a straight line  reflectance = gain * value + offset  per band.

* one target  -> gain only (the line passes through zero): the usual single
                 grey-panel calibration of MicaSense / Parrot / DJI P4M kits;
* two or more -> least-squares gain and offset, which also removes haze / path
                 radiance (the offset).

``irradiance_ratio`` corrects a flight when the sunlight changed between the
panel shot and the flight (from a downwelling light sensor: panel-time
irradiance / flight-time irradiance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

BANDS = ("green", "red", "red_edge", "nir")


@dataclass
class Target:
    values: Dict[str, float]         # mean image value of the target, per band
    reflectance: Dict[str, float]    # its known reflectance (0-1), per band


def target_from_region(bands: Dict[str, np.ndarray], box: Tuple[int, int, int, int]) -> Dict[str, float]:
    """Mean value per band inside a pixel box (row0, col0, row1, col1), using the centre 60 % to avoid edges."""
    r0, c0, r1, c1 = box
    if r1 <= r0 or c1 <= c0:
        raise ValueError("Empty panel box")
    dr, dc = int((r1 - r0) * 0.2), int((c1 - c0) * 0.2)
    out = {}
    for b in BANDS:
        patch = np.asarray(bands[b])[r0 + dr:r1 - dr or None, c0 + dc:c1 - dc or None].astype(np.float64)
        patch = patch[np.isfinite(patch)]
        if patch.size == 0:
            raise ValueError("Panel box lies outside the image")
        out[b] = float(np.median(patch))
    return out


def fit(targets: List[Target]) -> Dict[str, Tuple[float, float]]:
    """(gain, offset) per band."""
    if not targets:
        raise ValueError("Need at least one calibration target")
    coef = {}
    for b in BANDS:
        x = np.array([t.values[b] for t in targets], dtype=np.float64)
        y = np.array([t.reflectance[b] for t in targets], dtype=np.float64)
        if np.any(x <= 0):
            raise ValueError(f"Target value for {b} must be positive")
        if len(targets) == 1 or np.ptp(x) < 1e-9:
            coef[b] = (float(np.sum(x * y) / np.sum(x * x)), 0.0)
        else:
            g, o = np.polyfit(x, y, 1)
            coef[b] = (float(g), float(o))
    return coef


def apply(bands: Dict[str, np.ndarray], coef: Dict[str, Tuple[float, float]],
          irradiance_ratio: float = 1.0) -> Dict[str, np.ndarray]:
    out = dict(bands)
    for b in BANDS:
        g, o = coef[b]
        out[b] = np.clip((np.asarray(bands[b], dtype=np.float64) * g * irradiance_ratio + o), 0.0, 1.0).astype(np.float32)
    return out


def calibrate_image(img, targets: List[Target], irradiance_ratio: float = 1.0):
    """Calibrate a MultispectralImage in place; returns a report."""
    before = _ndvi_p50(img.bands, getattr(img, "valid_mask", None))
    coef = fit(targets)
    img.bands = apply(img.bands, coef, irradiance_ratio)
    after = _ndvi_p50(img.bands, getattr(img, "valid_mask", None))
    return {"method": "empirical line (gain only)" if len(targets) == 1 else "empirical line (gain + offset)",
            "targets": len(targets), "irradiance_ratio": irradiance_ratio,
            "coefficients": {b: {"gain": round(g, 6), "offset": round(o, 5)} for b, (g, o) in coef.items()},
            "ndvi_median_before": round(before, 3), "ndvi_median_after": round(after, 3)}


def _ndvi_p50(bands, mask=None) -> float:
    nir, red = np.asarray(bands["nir"], dtype=np.float64), np.asarray(bands["red"], dtype=np.float64)
    ndvi = (nir - red) / np.maximum(nir + red, 1e-9)
    if mask is not None:
        ndvi = ndvi[mask]
    return float(np.nanmedian(ndvi))


# Typical grey calibration panel (e.g. ~50 % Lambertian panel). Always prefer the
# panel's own certificate values; these are only a starting point.
DEFAULT_PANEL = {"green": 0.49, "red": 0.49, "red_edge": 0.49, "nir": 0.49}
