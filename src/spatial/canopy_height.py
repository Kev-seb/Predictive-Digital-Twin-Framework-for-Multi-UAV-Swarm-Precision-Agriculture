"""
canopy_height.py - real crop height from drone photogrammetry, for the twin and the 3D scene.

Input: the DSM (digital surface model, metres) that OpenDroneMap / Pix4D / Metashape / DJI Terra
produce from an RGB flight with ~75 % overlap. Canopy height = DSM - ground (DTM).

Ground, in order of preference:
1. a DTM GeoTIFF: best is the DSM of a bare-field flight before transplanting (same software, same
   ground control), resampled onto this DSM;
2. otherwise a plane fitted to the lowest points of each tile (bunds, gaps, water between hills).
   Paddy fields are laser-levelled, so a plane is a fair ground model; a closed canopy with no
   visible ground anywhere makes this underestimate height, which the report flags.

Uses: per-cell canopy height in the twin's grid (the 3D scene grows each cell to its measured
height instead of guessing from NDVI), the height expected for the growth stage, and lodging:
after heading, cells far shorter than the field's typical height are likely flattened by wind/rain.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

# Typical height of semi-dwarf irrigated rice (e.g. ADT / CO / BPT varieties) by stage, metres.
EXPECTED_HEIGHT_M = {"Nursery": (0.10, 0.30), "Vegetative": (0.30, 0.65), "Booting": (0.65, 0.90),
                     "Flowering": (0.80, 1.10), "Mature": (0.80, 1.05)}       # the twin's stages
LODGING_STAGES = {"Flowering", "Mature"}
LODGING_RATIO = 0.6          # a cell under 60 % of the field's median height after heading
MAX_PLAUSIBLE_M = 2.0        # rice taller than this is a tree, a bund hut or a photogrammetry spike


def read_raster(path, max_side: int = 2048):
    """(array float32 with NaN for no-data, transform, crs, pixel size m)."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        h, w = src.height, src.width
        scale = max(1.0, max(h, w) / max_side)
        oh, ow = int(round(h / scale)), int(round(w / scale))
        a = src.read(1, out_shape=(oh, ow), resampling=Resampling.average).astype(np.float32)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        a[a < -1000] = np.nan                                    # common -9999 / -32767 fills
        transform = src.transform * src.transform.scale(w / ow, h / oh)
        crs = src.crs
        px = abs(transform.a)
        if crs is not None and crs.is_geographic:
            px *= 111_320.0 * np.cos(np.radians(transform.f))
    return a, transform, crs, float(px)


def fit_ground_plane(dsm: np.ndarray, tile_px: int = 32, pct: float = 2.0) -> Tuple[np.ndarray, dict]:
    """Plane through the low points (pct-th percentile) of each tile: z = a*row + b*col + c."""
    h, w = dsm.shape
    pts = []
    for r0 in range(0, h, tile_px):
        for c0 in range(0, w, tile_px):
            t = dsm[r0:r0 + tile_px, c0:c0 + tile_px]
            if np.isfinite(t).sum() < max(8, t.size // 4):
                continue
            z = np.nanpercentile(t, pct)
            rr, cc = np.nonzero(np.isfinite(t) & (t <= z))
            pts.append((r0 + rr.mean(), c0 + cc.mean(), z))
    if len(pts) < 3:
        raise ValueError("Too little valid elevation data to find the ground")
    P = np.array(pts)
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    # one robust pass: drop tiles whose low point sits well above the plane (no ground visible there)
    res = P[:, 2] - A @ coef
    keep = res < np.percentile(res, 75) + 0.05
    if keep.sum() >= 3:
        coef, *_ = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None)
        res = P[keep, 2] - A[keep] @ coef
    rr, cc = np.mgrid[0:h, 0:w]
    ground = (coef[0] * rr + coef[1] * cc + coef[2]).astype(np.float32)
    return ground, {"method": "plane through tile low points", "tiles": int(len(P)),
                    "ground_rmse_m": round(float(np.sqrt(np.mean(res ** 2))), 3),
                    "slope_pct": round(float(np.hypot(coef[0], coef[1]) * 100.0), 3)}


def canopy_height(dsm: np.ndarray, dtm: Optional[np.ndarray] = None, pixel_m: float = 0.05) -> Tuple[np.ndarray, dict]:
    """Canopy height model (m) and a report."""
    if dtm is not None:
        if dtm.shape != dsm.shape:
            raise ValueError(f"DTM shape {dtm.shape} differs from DSM {dsm.shape}; resample it first")
        ground, rep = dtm, {"method": "DTM (bare-field flight)"}
    else:
        tile = max(8, int(round(2.0 / max(pixel_m, 1e-3))))           # ~2 m tiles
        ground, rep = fit_ground_plane(dsm, tile_px=tile)
    chm = dsm - ground
    spikes = int(np.nansum(chm > MAX_PLAUSIBLE_M))
    chm = np.where(chm > MAX_PLAUSIBLE_M, np.nan, np.clip(chm, 0.0, None)).astype(np.float32)
    valid = np.isfinite(chm)
    rep.update({"valid_pct": round(float(100 * valid.mean()), 1), "spikes_removed": spikes,
                "median_m": round(float(np.nanmedian(chm)), 3) if valid.any() else None,
                "p95_m": round(float(np.nanpercentile(chm, 95)), 3) if valid.any() else None})
    if dtm is None and valid.any() and float(np.nanpercentile(chm, 10)) > 0.25:
        rep["warning"] = ("Little bare ground was visible, so the ground plane may sit on the canopy and "
                          "heights read low. Fly once before transplanting and pass that DSM as the DTM.")
    return chm, rep


def to_grid(chm: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Per-cell canopy height: the 90th percentile of each block (the canopy top, not the gaps between hills)."""
    h, w = chm.shape
    out = np.full((rows, cols), np.nan, dtype=np.float32)
    re, ce = np.linspace(0, h, rows + 1).astype(int), np.linspace(0, w, cols + 1).astype(int)
    for r in range(rows):
        for c in range(cols):
            b = chm[re[r]:max(re[r + 1], re[r] + 1), ce[c]:max(ce[c + 1], ce[c] + 1)]
            if np.isfinite(b).any():
                out[r, c] = np.nanpercentile(b, 90)
    if np.isnan(out).any() and np.isfinite(out).any():
        out[np.isnan(out)] = np.nanmedian(out)
    return out


def assess(grid_h: np.ndarray, growth_stage: Optional[str]) -> Dict:
    """Height vs the stage's expected range, uniformity, and likely lodging."""
    med = float(np.nanmedian(grid_h))
    lo, hi = EXPECTED_HEIGHT_M.get(growth_stage or "", (None, None))
    out = {"median_m": round(med, 3), "cv_pct": round(float(100 * np.nanstd(grid_h) / max(med, 1e-6)), 1),
           "expected_m": [lo, hi] if lo is not None else None}
    if lo is not None:
        out["vs_expected"] = "short" if med < lo else "tall" if med > hi else "as expected"
    lodged = np.zeros_like(grid_h, dtype=bool)
    if (growth_stage or "") in LODGING_STAGES and med > 0.3:
        lodged = grid_h < LODGING_RATIO * med
    out["lodging_cells"] = int(lodged.sum())
    out["lodging_pct"] = round(float(100 * lodged.mean()), 1)
    out["lodging_mask"] = lodged
    return out


def from_files(dsm_path, dtm_path=None, rows: int = 40, cols: int = 40, growth_stage: Optional[str] = None):
    """DSM (and optional DTM) GeoTIFFs -> (per-cell height grid, report)."""
    dsm, transform, crs, px = read_raster(dsm_path)
    dtm = None
    if dtm_path:
        import rasterio
        from rasterio.warp import Resampling, reproject
        dtm = np.full_like(dsm, np.nan)
        with rasterio.open(dtm_path) as src:
            reproject(rasterio.band(src, 1), dtm, dst_transform=transform, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
    chm, rep = canopy_height(dsm, dtm, px)
    grid = to_grid(chm, rows, cols)
    a = assess(grid, growth_stage)
    rep.update({k: v for k, v in a.items() if k != "lodging_mask"}, pixel_m=round(px, 3))
    return grid, a["lodging_mask"], rep
