"""
Irrigation scheduling on the twin: continuous flooding vs alternate wetting and drying (AWD).

AWD (IRRI "safe AWD"): let the ponded water drop until the water table in a
field water tube is 15 cm below the soil surface, then re-flood; keep the field
flooded around flowering (the crop's most water-sensitive stage). In the
twin's water balance, a water table at -15 cm is a root-zone saturation of
0.85, where its drought stress starts (ground_truth.py uses the same anchors).

Both policies are run forward on forks of the twin under the forecast:
  * continuous flooding: the field's canal rotation, topping up every turn;
  * AWD: no rotation; a zone is re-flooded (precision irrigation) on the day
    its mean water level falls below the threshold.
The result: irrigation water per hectare, the yield either way, the pumping
cost saved, and the day each zone will next need water under AWD.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.ai_engine.economics import Prices
from src.twin_core.paddy_model import stage_for_gdd

AWD_THRESHOLD_CM = -15.0
FLOWERING_KEEP_MM = 20.0        # around flowering: re-flood when the ponded water drops below this
SAT_PER_CM = 0.01
PUMP_RS_PER_HA_MM = 20.0        # 1 mm on 1 ha = 10 m3; diesel/electric pumping ~Rs 1.5-3 per m3 (edit locally)


def water_level_cm(state) -> np.ndarray:
    """Water level per cell: ponded depth (+) or the water table below the surface (-)."""
    h = state.aux["water_mm"].astype(np.float64)
    s = state.aux["soil_sat"].astype(np.float64)
    return np.where(h > 0, h / 10.0, (s - 1.0) / SAT_PER_CM)


def _zone_levels(twin, state) -> Dict[int, float]:
    lvl = water_level_cm(state)
    return {int(z): float(lvl[twin.zone_labels == z].mean()) for z in twin.zone_names
            if (twin.zone_labels == z).any()}


def compare(twin, weather: Sequence[Dict[str, Any]], harvest_fn: Callable[[Any], float],
            horizon_days: int = 21, threshold_cm: float = AWD_THRESHOLD_CM,
            pump_rs_per_ha_mm: float = PUMP_RS_PER_HA_MM, prices: Prices = Prices()) -> Dict[str, Any]:
    weather = list(weather)[:horizon_days]
    while weather and len(weather) < horizon_days:
        weather.append(weather[-1])

    # Continuous flooding: the field as it is managed now (canal rotation).
    cf = twin.fork()
    cf.state.scalars["irrigation_mm"] = 0.0
    cf.step(days=horizon_days, weather=weather or None)

    # AWD: no rotation; re-flood a zone when its water level falls below the threshold.
    awd = twin.fork()
    awd.params = dataclasses.replace(twin.params, irrigation_interval_days=0)
    awd._sim = None
    awd.state.scalars["irrigation_mm"] = 0.0
    first_irrigation: Dict[int, Optional[int]] = {int(z): None for z in twin.zone_names}
    events = 0
    for d in range(1, horizon_days + 1):
        stage = stage_for_gdd(awd.params, awd.state.scalars.get("gdd", 0.0))
        levels = _zone_levels(awd, awd.state)
        keep = FLOWERING_KEEP_MM / 10.0 if stage == "Flowering" else threshold_cm
        dry = [z for z, lv in levels.items() if lv < keep and stage != "Mature"]
        plan = [{"day": 1, "zone_id": z, "type": "Precision Irrigation"} for z in dry]
        for z in dry:
            if first_irrigation[z] is None:
                first_irrigation[z] = d
        events += len(dry)
        awd.step(days=1, weather=[weather[d - 1]] if weather else None, interventions=plan)

    cf_mm = float(cf.state.scalars.get("irrigation_mm", 0.0))
    awd_mm = float(awd.state.scalars.get("irrigation_mm", 0.0))
    cf_h, awd_h = harvest_fn(cf), harvest_fn(awd)
    grid = twin.state.grid
    area_ha = grid.rows * grid.cols * grid.cell_size_m ** 2 / 10_000.0
    saved_mm = cf_mm - awd_mm
    yield_rs = (awd_h - cf_h) * area_ha * 10.0 * prices.paddy_rs_quintal
    pump_rs = saved_mm * area_ha * pump_rs_per_ha_mm
    now = _zone_levels(twin, twin.state)
    return {
        "horizon_days": horizon_days, "threshold_cm": threshold_cm, "area_ha": round(area_ha, 3),
        "continuous": {"irrigation_mm": round(cf_mm, 1), "harvest_t_ha": round(cf_h, 3)},
        "awd": {"irrigation_mm": round(awd_mm, 1), "harvest_t_ha": round(awd_h, 3), "zone_irrigations": events},
        "water_saved_mm": round(saved_mm, 1),
        "water_saved_pct": round(saved_mm / cf_mm * 100, 1) if cf_mm > 0 else 0.0,
        "water_saved_m3": round(saved_mm * area_ha * 10.0, 0),
        "pumping_saved_rs": round(pump_rs, 0), "yield_change_rs": round(yield_rs, 0),
        "net_rs": round(pump_rs + yield_rs, 0),
        "zones": [{"zone_id": z, "zone": twin.zone_names[z], "water_level_cm": round(now.get(z, 0.0), 1),
                   "next_irrigation_day": first_irrigation[z]} for z in sorted(first_irrigation)],
        "recommendation": _advice(saved_mm, cf_mm, awd_h - cf_h, first_irrigation),
    }


def _advice(saved_mm: float, cf_mm: float, dy: float, first: Dict[int, Optional[int]]) -> str:
    soon = sorted(z for z, d in first.items() if d is not None and d <= 2)
    if cf_mm <= 0 and saved_mm <= 0:
        return "Rain covers the crop's water needs in this window; no irrigation is needed either way."
    txt = (f"AWD saves about {saved_mm:.0f} mm of irrigation ({saved_mm / max(cf_mm, 1e-6) * 100:.0f}%) "
           f"with a yield change of {dy:+.2f} t/ha.")
    if dy < -0.05:
        txt += " The yield loss is noticeable: use a shallower threshold or keep flooding."
    if soon:
        txt += f" Zones {', '.join(str(z) for z in soon)} need water within 2 days."
    return txt
