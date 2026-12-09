"""
Sentinel-2 L2A NDVI for the twin, between drone flights.

Free, no account: scenes are found in the Earth Search STAC catalogue
(Element 84, AWS open data) and read as cloud-optimised GeoTIFFs, only the
few pixels over the field.

Observation model for one twin cell under a 10 m pixel:
  * value: NDVI of the pixel containing the cell centre (B04 red, B08 NIR,
    surface reflectance = DN * scale + offset from the item metadata);
  * clouds: only Scene Classification (SCL) classes 4 vegetation, 5 bare soil
    and 6 water are kept; shadows, clouds, cirrus and snow are masked;
  * error variance: sensor + atmospheric correction (sd ~0.04) plus the
    representativeness error of a 10 m pixel standing for a smaller cell
    (sd ~0.05 within a paddy pixel), so one scene counts for less than a drone
    image of the same cells;
  * bias: satellite and drone NDVI differ (bands, viewing geometry, mixed
    pixels). The mean difference to the twin is tracked where the twin is
    confident, and removed before assimilation.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.request
from typing import Any, Callable, Dict, List, Optional

import numpy as np

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-l2a"
CLEAR_SCL = (4, 5, 6)
OBS_VAR = 0.04 ** 2 + 0.05 ** 2
BIAS_ALPHA = 0.3                 # EWMA weight of a new bias estimate
BIAS_MAX_TWIN_VAR = 0.003        # only cells the twin knows well inform the bias
DEFAULT_SCALE, DEFAULT_OFFSET = 1e-4, -0.1   # processing baseline >= 04.00 (Jan 2022)


def field_bbox(grid) -> List[float]:
    lat_n, lon_w = grid.cell_center_latlon(0, 0)
    lat_s, lon_e = grid.cell_center_latlon(grid.rows - 1, grid.cols - 1)
    pad = grid.cell_size_m / 111_000
    return [min(lon_w, lon_e) - pad, min(lat_s, lat_n) - pad, max(lon_w, lon_e) + pad, max(lat_s, lat_n) + pad]


def search(bbox: List[float], start: dt.date, end: dt.date, max_cloud: float = 60.0,
           limit: int = 20) -> List[Dict[str, Any]]:
    body = {"collections": [COLLECTION], "bbox": bbox, "limit": limit,
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "sortby": [{"field": "properties.datetime", "direction": "desc"}]}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "paddytwin"})
    with urllib.request.urlopen(req, timeout=30) as r:
        feats = json.loads(r.read())["features"]
    out = []
    for f in feats:
        a = f["assets"]
        if not all(k in a for k in ("red", "nir", "scl")):
            continue
        out.append({"id": f["id"], "datetime": f["properties"]["datetime"],
                    "cloud_cover": f["properties"].get("eo:cloud_cover"),
                    "red": _asset(a["red"]), "nir": _asset(a["nir"]), "scl": {"href": a["scl"]["href"]}})
    return out


def _asset(a: Dict[str, Any]) -> Dict[str, Any]:
    rb = (a.get("raster:bands") or [{}])[0]
    return {"href": a["href"], "scale": rb.get("scale", DEFAULT_SCALE), "offset": rb.get("offset", DEFAULT_OFFSET)}


def sample_cells(href: str, grid) -> np.ndarray:
    """Value of the raster pixel under each twin cell centre, shape (rows, cols)."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import from_bounds

    rr, cc = np.mgrid[0:grid.rows, 0:grid.cols]
    lats = np.empty(rr.shape)
    lons = np.empty(rr.shape)
    for r in range(grid.rows):
        for c in range(grid.cols):
            lats[r, c], lons[r, c] = grid.cell_center_latlon(r, c)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
        with rasterio.open(href) as src:
            xs, ys = transform("EPSG:4326", src.crs, lons.ravel().tolist(), lats.ravel().tolist())
            xs, ys = np.array(xs), np.array(ys)
            res = abs(src.transform.a)
            win = from_bounds(xs.min() - res, ys.min() - res, xs.max() + res, ys.max() + res, src.transform)
            win = win.round_offsets().round_lengths()
            data = src.read(1, window=win, boundless=True, fill_value=0)
            wt = src.window_transform(win)
            cols = np.floor((xs - wt.c) / wt.a).astype(int)
            rows = np.floor((ys - wt.f) / wt.e).astype(int)
            inside = (rows >= 0) & (rows < data.shape[0]) & (cols >= 0) & (cols < data.shape[1])
            vals = np.full(xs.shape, np.nan)
            vals[inside] = data[rows[inside], cols[inside]]
    return vals.reshape(grid.rows, grid.cols)


def scene_ndvi(item: Dict[str, Any], grid, sampler: Callable = sample_cells) -> Dict[str, Any]:
    scl = sampler(item["scl"]["href"], grid)
    clear = np.isin(scl, CLEAR_SCL)
    if not clear.any():           # all cloud: skip reading the bands
        return {"id": item["id"], "date": item["datetime"][:10], "ndvi": np.full(scl.shape, np.nan),
                "clear_fraction": 0.0, "offset_applied": None}
    dn_red = sampler(item["red"]["href"], grid)
    dn_nir = sampler(item["nir"]["href"], grid)
    # The catalogue's offset (-0.1) assumes DNs carry the +1000 BOA offset of
    # processing baseline >= 04.00. Some items' DNs do not (land red DNs far below
    # 1000), and subtracting it would make reflectance negative: check the data.
    has_offset = bool(np.nanpercentile(dn_red[clear], 5) >= 1000)
    off_r = item["red"]["offset"] if has_offset else 0.0
    off_n = item["nir"]["offset"] if has_offset else 0.0
    red = dn_red * item["red"]["scale"] + off_r
    nir = dn_nir * item["nir"]["scale"] + off_n
    clear &= (red > 0) & (nir > 0)
    ndvi = np.where(clear, (nir - red) / np.maximum(nir + red, 1e-6), np.nan)
    return {"id": item["id"], "date": item["datetime"][:10], "ndvi": ndvi,
            "clear_fraction": float(clear.mean()), "offset_applied": has_offset}


def assimilate_scene(twin, scene: Dict[str, Any], bias_state: Dict[str, float]) -> Dict[str, Any]:
    """Bias-correct and assimilate one scene; ``bias_state`` (a dict kept by the caller) holds the running bias."""
    z = scene["ndvi"]
    ok = np.isfinite(z)
    if not ok.any():
        return {"assimilated": False, "reason": "no clear pixels over the field"}
    x, p = twin.state.mean["ndvi"], twin.state.var["ndvi"]
    sure = ok & (p < BIAS_MAX_TWIN_VAR)
    if sure.sum() >= 10:
        est = float(np.mean(z[sure] - x[sure]))
        old = bias_state.get("bias")
        bias_state["bias"] = est if old is None else (1 - BIAS_ALPHA) * old + BIAS_ALPHA * est
        bias_state["n"] = bias_state.get("n", 0) + 1
    bias = float(bias_state.get("bias") or 0.0)
    before = float(np.sqrt(np.nanmean(p[ok])))
    res = twin.observe_grid("ndvi", np.where(ok, z - bias, np.nan), source="sentinel2", obs_var=OBS_VAR)
    return {"assimilated": True, "scene": scene["id"], "date": scene["date"],
            "clear_fraction": round(scene["clear_fraction"], 3), "bias_removed": round(bias, 4),
            "ndvi_mean_scene": round(float(np.nanmean(z)), 4),
            "twin_sd_before": round(before, 4), "twin_sd_after": round(float(np.sqrt(np.nanmean(twin.state.var["ndvi"][ok]))), 4),
            "results": res}


def latest_clear(grid, days_back: int = 20, max_cloud: float = 60.0, min_clear: float = 0.5,
                 today: Optional[dt.date] = None, sampler: Callable = sample_cells,
                 searcher: Callable = search) -> Dict[str, Any]:
    """Newest scene in the window with at least ``min_clear`` of the field cloud-free."""
    today = today or dt.date.today()
    items = searcher(field_bbox(grid), today - dt.timedelta(days=days_back), today, max_cloud)
    tried = []
    for item in items[:6]:
        sc = scene_ndvi(item, grid, sampler)
        tried.append({"id": item["id"], "date": sc["date"], "clear_fraction": round(sc["clear_fraction"], 3)})
        if sc["clear_fraction"] >= min_clear:
            return {"scene": sc, "tried": tried}
    return {"scene": None, "tried": tried}
