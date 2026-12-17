"""
Season plan: week-by-week nitrogen and fungicide decisions, planned on the twin.

Receding-horizon rollout (model-predictive control). At each weekly decision
point the candidate actions (nothing, nitrogen top-dress, fungicide on the
flagged zones, both) are run forward on forks of the twin to maturity, for a
few weather futures (ensemble members for the forecast weeks, then seasonal
synthetic weather), and scored as harvest value minus cost. The best action is
applied, the plan moves one week on, and the choice is made again. This is
approximate dynamic programming with a one-step lookahead and a rollout of
"do nothing more" afterwards: it values an action by what it does to the
final harvest, which the 7-day what-ifs cannot see.

The plan is advice for the season ahead; it is re-planned whenever the twin
gets new observations.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.ai_engine.economics import ACRE_HA, Prices
from src.twin_core.paddy_model import stage_for_gdd
from src.twin_core.weather_feed import synthetic_weather

ACTIONS = ("none", "nitrogen", "spray", "nitrogen+spray")
N_KG_HA_PER_TOPDRESS = 30.0        # one split of a ~120 kg N/ha paddy recommendation
GDD_PER_DAY = 18.0                 # typical tropical paddy (mean ~28 C, base 10 C)
MAX_SPRAYS = 3                     # label limits and fungicide-resistance management
MIN_SPRAY_GAP_DAYS = 10
MAX_N_SPLITS = 2                   # top-dress splits left after basal fertiliser
PLAUSIBLE_GAIN_T_HA = 1.0          # a single action gaining more than this flags an uncalibrated response


def days_to_maturity(twin) -> int:
    gdd = float(twin.state.scalars.get("gdd", 0.0))
    return int(max(0.0, (twin.params.gdd_harvest - gdd) / GDD_PER_DAY))


def _cost(action: str, field_ha: float, spray_ha: float, prices: Prices, product_l_ha: float) -> float:
    c = 0.0
    if "nitrogen" in action:
        c += N_KG_HA_PER_TOPDRESS * field_ha * prices.rs_kg_n
    if "spray" in action and spray_ha > 0:
        c += spray_ha * (product_l_ha * prices.fungicide_rs_l + prices.drone_rs_acre / ACRE_HA)
    return c


def _interventions(action: str, twin, spray_zones: List[int]) -> List[Dict[str, Any]]:
    out = []
    if "nitrogen" in action:
        out += [{"day": 1, "zone_id": z, "type": "Nutrient Top-Dress"} for z in twin.zone_names]
    if "spray" in action:
        out += [{"day": 1, "zone_id": z, "type": "Fungicide Spray"} for z in spray_zones]
    return out


def plan(twin, harvest_fn: Callable[[Any], float], members: Optional[List[Sequence[Dict[str, Any]]]] = None,
         max_weeks: int = 12, samples: int = 3, fungus_threshold: float = 0.2, min_infected_frac: float = 0.1,
         prices: Prices = Prices(), product_l_ha: float = 1.0, seed: int = 0,
         max_sprays: int = MAX_SPRAYS, max_n_splits: int = MAX_N_SPLITS) -> Dict[str, Any]:
    from src.twin_core.decisions import zone_risk

    grid = twin.state.grid
    cell_ha = grid.cell_size_m ** 2 / 10_000.0
    field_ha = grid.rows * grid.cols * cell_ha
    rs_per_t = 10.0 * prices.paddy_rs_quintal
    total_days = days_to_maturity(twin)
    if total_days < 7:
        return {"weeks": [], "note": "The crop is at or near maturity: nothing left to plan."}

    # Weather futures for the whole season: ensemble members, then seasonal synthetic weather.
    futures = []
    for k in range(samples):
        head = list(members[k % len(members)]) if members else []
        tail = synthetic_weather(max(0, total_days - len(head)) + 7, seed=seed + 31 * k)
        futures.append((head + tail)[:total_days + 7])

    state = twin.fork()
    day0 = 0
    weeks, total_cost, applied = [], 0.0, []
    sprays, n_splits, last_spray = 0, 0, -10 ** 6
    warnings: List[str] = []
    for week in range(min(max_weeks, total_days // 7)):
        left = days_to_maturity(state)
        if left < 7:
            break
        risk = zone_risk(state, fungus_threshold)
        spray_zones = [r["zone_id"] for r in risk if r["infected_share"] >= min_infected_frac]
        spray_ha = float(np.isin(state.zone_labels, spray_zones).sum()) * cell_ha if spray_zones else 0.0
        n_mean = float(np.mean(state.state.mean["nitrogen"]))
        stage = stage_for_gdd(state.params, state.state.scalars.get("gdd", 0.0))
        can_spray = bool(spray_zones) and sprays < max_sprays and day0 - last_spray >= MIN_SPRAY_GAP_DAYS
        can_n = n_splits < max_n_splits and stage in ("Vegetative", "Booting")
        candidates = [a for a in ACTIONS if ("spray" not in a or can_spray) and ("nitrogen" not in a or can_n)]

        def value(action: str) -> np.ndarray:
            out = []
            for k in range(samples):
                f = state.fork()
                w = futures[k][day0:day0 + left]
                f.step(days=left, weather=w, interventions=_interventions(action, state, spray_zones))
                out.append(harvest_fn(f))
            return np.array(out)

        base = value("none")
        scored = []
        for a in candidates:
            h = base if a == "none" else value(a)
            gain = (h - base) * field_ha * rs_per_t - _cost(a, field_ha, spray_ha, prices, product_l_ha)
            scored.append((a, float(gain.mean()), float((gain > 0).mean())))
        best = max(scored, key=lambda x: x[1])
        cost = _cost(best[0], field_ha, spray_ha, prices, product_l_ha)
        gain_t_ha = (best[1] + cost) / max(field_ha * rs_per_t, 1e-9)
        if gain_t_ha > PLAUSIBLE_GAIN_T_HA:
            warnings.append(f"Week {week + 1}: '{best[0]}' gains {gain_t_ha:.1f} t/ha in the model, more than the "
                            f"~{PLAUSIBLE_GAIN_T_HA:.0f} t/ha usually seen in trials: the twin's response to it is "
                            f"not calibrated for this field.")
        if "spray" in best[0]:
            sprays, last_spray = sprays + 1, day0
        if "nitrogen" in best[0]:
            n_splits += 1
        weeks.append({"week": week + 1, "day": day0 + 1, "stage": stage, "nitrogen_mean": round(n_mean, 3),
                      "flagged_zones": spray_zones, "action": best[0], "expected_gain_rs": round(best[1], 0),
                      "chance_it_pays": round(best[2], 2), "cost_rs": round(cost, 0),
                      "options": [{"action": a, "gain_rs": round(g, 0), "chance_it_pays": round(p, 2)}
                                  for a, g, p in scored]})
        if best[0] != "none":
            total_cost += cost
            applied.append((week + 1, best[0]))
        # Move the plan one week on, with the chosen action, in the first future.
        state.step(days=7, weather=futures[0][day0:day0 + 7],
                   interventions=_interventions(best[0], state, spray_zones))
        day0 += 7

    final = harvest_fn(state)
    return {"weeks": weeks, "days_to_maturity": total_days, "samples": samples, "warnings": warnings,
            "limits": {"max_sprays": max_sprays, "min_spray_gap_days": MIN_SPRAY_GAP_DAYS,
                       "max_n_splits": max_n_splits},
            "planned_cost_rs": round(total_cost, 0), "expected_harvest_t_ha": round(final, 3),
            "summary": (", ".join(f"week {w}: {a}" for w, a in applied) or "No action pays this season")
            + f"; expected harvest {final:.2f} t/ha."}
