"""
Field measurements -> the twin.

Observation operators map what people and sensors measure in a paddy field
onto the twin's layers (0-1 scales), with an error variance for each. The
mappings are standard agronomic anchors and must be re-fitted to local data:

* SPAD (chlorophyll meter): ~35 is the usual critical value for rice N
  top-dressing (IRRI / leaf colour chart 4), mapped to the twin's
  "nitrogen sufficient" level (0.35).
* Leaf N (% dry weight): ~2.8 % at active tillering is sufficient.
* Disease score: IRRI Standard Evaluation System 0-9, converted to the share
  of leaf area affected (0, <1, 1-5, 6-25, 26-50, >50 %).
* Water depth (cm, field water tube; negative = below the soil surface, as in
  alternate wetting and drying): ponded water fills the top of the twin's
  moisture scale; below the surface the root zone's saturation falls 0.15 per
  15 cm, so the AWD "safe" threshold of -15 cm is where the crop model's
  drought stress begins (saturation 0.85) and wilting (0.55) is near -45 cm.
* Soil moisture (volumetric %): ~50 % is saturation for puddled paddy soil.
* Yield (t/ha): not assimilated; used to check the twin's harvest forecast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

KINDS = {
    "spad": "SPAD chlorophyll reading",
    "leaf_n_pct": "Leaf nitrogen (% dry weight)",
    "disease_ses": "Disease score (IRRI SES 0-9)",
    "water_depth_cm": "Field water depth (cm, negative below soil)",
    "soil_vwc_pct": "Soil moisture (volumetric %)",
    "yield_t_ha": "Harvested yield (t/ha)",
}

N_SUFFICIENT = 0.35          # the twin's nitrogen level at which growth is not N-limited
SPAD_CRITICAL = 35.0
LEAF_N_SUFFICIENT_PCT = 2.8
SES_AREA = [(0, 0.0), (1, 0.005), (3, 0.03), (5, 0.155), (7, 0.38), (9, 0.75)]
FULL_DEPTH_CM = 6.0          # PaddyParams.moisture_full_depth_mm / 10
SAT_PER_CM = 0.01            # root-zone saturation lost per cm the water table falls
SATURATION_VWC_PCT = 50.0

# Error variance of each converted reading on the twin's 0-1 scale: the
# instrument error plus the error of the conversion itself.
OBS_VAR = {"spad": 0.004, "leaf_n_pct": 0.003, "disease_ses": 0.003,
           "water_depth_cm": 0.0025, "soil_vwc_pct": 0.004}


@dataclass
class Converted:
    layer: str
    value: float
    var: float


def convert(kind: str, value: float) -> Optional[Converted]:
    """One measurement -> (twin layer, value on the 0-1 scale, error variance); None for yield."""
    v = float(value)
    if kind == "spad":
        return Converted("nitrogen", float(np.clip(N_SUFFICIENT * v / SPAD_CRITICAL, 0, 1)), OBS_VAR[kind])
    if kind == "leaf_n_pct":
        return Converted("nitrogen", float(np.clip(N_SUFFICIENT * v / LEAF_N_SUFFICIENT_PCT, 0, 1)), OBS_VAR[kind])
    if kind == "disease_ses":
        xs, ys = zip(*SES_AREA)
        return Converted("fungus", float(np.interp(np.clip(v, 0, 9), xs, ys)), OBS_VAR[kind])
    if kind == "water_depth_cm":
        if v >= 0:
            m = 0.6 + 0.4 * min(v / FULL_DEPTH_CM, 1.0)
        else:
            m = 0.6 * max(0.0, 1.0 + SAT_PER_CM * v)
        return Converted("moisture", float(m), OBS_VAR[kind])
    if kind == "soil_vwc_pct":
        return Converted("moisture", float(np.clip(0.6 * v / SATURATION_VWC_PCT, 0, 0.6)), OBS_VAR[kind])
    if kind == "yield_t_ha":
        return None
    raise ValueError(f"Unknown measurement '{kind}'. Known: {', '.join(KINDS)}")


def zone_center(twin, zone_id: int) -> Tuple[float, float]:
    rows, cols = np.nonzero(twin.zone_labels == zone_id)
    if rows.size == 0:
        raise ValueError(f"Unknown zone {zone_id}")
    return twin.state.grid.cell_center_latlon(int(round(rows.mean())), int(round(cols.mean())))


def locate(twin, row: Dict[str, Any]) -> Tuple[float, float]:
    if row.get("lat") is not None and row.get("lon") is not None and not _nan(row["lat"]) and not _nan(row["lon"]):
        return float(row["lat"]), float(row["lon"])
    if row.get("zone_id") is not None and not _nan(row["zone_id"]):
        return zone_center(twin, int(row["zone_id"]))
    raise ValueError("Each measurement needs lat/lon or a zone_id")


def _nan(x) -> bool:
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def assimilate(twin, rows: Iterable[Dict[str, Any]], source: str = "ground_truth",
               harvest_map: Optional[Callable[[Any], np.ndarray]] = None) -> Dict[str, Any]:
    """
    Assimilate measurement rows ({kind, value, lat/lon or zone_id, ...}) into
    the twin. Yield rows are compared with ``harvest_map(twin)`` (t/ha per cell).
    """
    used, skipped, yields = [], [], []
    for i, row in enumerate(rows):
        try:
            kind = str(row["kind"]).strip()
            lat, lon = locate(twin, row)
            if twin.state.grid.latlon_to_cell(lat, lon) is None:
                raise ValueError("outside the field")
            conv = convert(kind, row["value"])
            if conv is None:
                yields.append({"row": i, "lat": lat, "lon": lon, "observed_t_ha": float(row["value"])})
                continue
            before = float(twin.state.mean[conv.layer][twin.state.grid.latlon_to_cell(lat, lon)])
            twin.observe_point(lat, lon, {conv.layer: conv.value}, source=source,
                               obs_var={conv.layer: conv.var}, footprint_m=float(row.get("footprint_m") or 2.0),
                               influence_radius_m=float(row.get("radius_m") or 6.0))
            after = float(twin.state.mean[conv.layer][twin.state.grid.latlon_to_cell(lat, lon)])
            used.append({"row": i, "kind": kind, "value": float(row["value"]), "layer": conv.layer,
                         "as_twin_value": round(conv.value, 4), "twin_before": round(before, 4),
                         "twin_after": round(after, 4)})
        except Exception as e:      # one bad row should not stop the rest
            skipped.append({"row": i, "error": str(e)})
    out: Dict[str, Any] = {"assimilated": used, "skipped": skipped}
    if yields:
        out["yield_check"] = yield_check(twin, yields, harvest_map)
    return out


def yield_check(twin, yields: List[Dict[str, Any]],
                harvest_map: Optional[Callable[[Any], np.ndarray]]) -> Dict[str, Any]:
    """Twin harvest forecast at each yield sample vs the harvested yield."""
    if harvest_map is None:
        return {"note": "no harvest model available"}
    hm = harvest_map(twin)
    for y in yields:
        cell = twin.state.grid.latlon_to_cell(y["lat"], y["lon"])
        y["predicted_t_ha"] = round(float(hm[cell]), 3) if cell is not None else None
    pairs = [(y["predicted_t_ha"], y["observed_t_ha"]) for y in yields if y["predicted_t_ha"] is not None]
    if not pairs:
        return {"samples": yields}
    p, o = np.array(pairs).T
    return {"samples": yields, "n": len(pairs), "rmse_t_ha": round(float(np.sqrt(np.mean((p - o) ** 2))), 3),
            "bias_t_ha": round(float(np.mean(p - o)), 3),
            "mape_pct": round(float(np.mean(np.abs(p - o) / np.maximum(o, 1e-6)) * 100), 1)}


def template_csv() -> str:
    return ("kind,value,lat,lon,zone_id,date,note\n"
            "spad,33.5,,,3,2026-12-01,flag leaf\n"
            "disease_ses,5,,,5,2026-12-01,blast lesions\n"
            "water_depth_cm,-8,,,1,2026-12-01,field water tube\n"
            "leaf_n_pct,2.4,,,7,2026-12-01,lab sample\n"
            "yield_t_ha,5.1,,,2,2027-02-15,crop cut 5x5 m\n")
