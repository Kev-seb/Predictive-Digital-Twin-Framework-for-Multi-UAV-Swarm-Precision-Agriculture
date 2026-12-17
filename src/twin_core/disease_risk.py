"""
Disease-specific infection risk from leaf wetness and temperature.

Generic infection model (Magarey et al. 2005, "A simple generic infection
model for foliar fungal plant pathogens", Phytopathology 95:92-100): a
pathogen infects when the leaf stays wet long enough for the temperature,

    W_req(T) = W_min / f(T),   f(T) = ((Tmax - T)/(Tmax - Topt)) * ((T - Tmin)/(Topt - Tmin))^((Topt - Tmin)/(Tmax - Topt))

and the day's infection index is min(1, W / W_req) with W the wet hours and T
their mean temperature. Leaf wetness is estimated from hourly weather:
relative humidity >= 90 % or rain (the RH-threshold method).

The cardinal temperatures and minimum wetness below are starting values from
the ranges reported for each pathogen; fit them to local disease records
(the infection index against new lesions seen while scouting).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

WET_RH = 90.0
VERY_WET_RH = 95.0          # sheath blight: a humid canopy micro-climate


@dataclass(frozen=True)
class Disease:
    key: str
    name: str
    pathogen: str
    t_min: float
    t_opt: float
    t_max: float
    w_min_h: float              # wet hours needed at the optimum temperature
    wet_key: str = "wet_hours"  # which wetness measure drives it
    canopy_closed_only: bool = False
    advice: str = ""


DISEASES: Sequence[Disease] = (
    Disease("blast", "Blast", "Magnaporthe oryzae", 15.0, 26.0, 34.0, 8.0,
            advice="Leaf blast needs long wet nights at 22-28 °C. Avoid excess nitrogen; tricyclazole "
                   "or azoxystrobin when lesions appear in the nursery or at tillering."),
    Disease("brown_spot", "Brown spot", "Bipolaris oryzae", 16.0, 27.0, 35.0, 10.0,
            advice="Brown spot is worse on nutrient-poor or water-stressed crops: correct potassium and "
                   "keep the field flooded; mancozeb or propiconazole if it spreads."),
    Disease("sheath_blight", "Sheath blight", "Rhizoctonia solani", 20.0, 30.0, 36.0, 10.0,
            wet_key="wet_hours_95", canopy_closed_only=True,
            advice="Sheath blight spreads in a dense, humid canopy after maximum tillering: wider spacing, "
                   "split nitrogen; validamycin or hexaconazole at the first sheath lesions."),
)


def temperature_response(d: Disease, t: float) -> float:
    if t <= d.t_min or t >= d.t_max:
        return 0.0
    a = (d.t_opt - d.t_min) / (d.t_max - d.t_opt)
    return ((d.t_max - t) / (d.t_max - d.t_opt)) * ((t - d.t_min) / (d.t_opt - d.t_min)) ** a


def infection_index(d: Disease, wet_hours: float, wet_temp: float) -> float:
    f = temperature_response(d, wet_temp)
    if f <= 0 or wet_hours <= 0:
        return 0.0
    return float(min(1.0, wet_hours / (d.w_min_h / f)))


def level(x: float) -> str:
    return "high" if x >= 0.7 else "moderate" if x >= 0.3 else "low"


def daily_risk(weather: Dict[str, Any], canopy_closed: bool = True) -> Dict[str, float]:
    """Infection index per disease for one day (needs wet_hours / wet_temp; estimated if missing)."""
    w = with_wetness(weather)
    out = {}
    for d in DISEASES:
        x = infection_index(d, float(w.get(d.wet_key, 0.0)), float(w["wet_temp"]))
        if d.canopy_closed_only and not canopy_closed:
            x *= 0.4
        out[d.key] = round(x, 3)
    return out


def outlook(weather: List[Dict[str, Any]], canopy_closed: bool = True, dates: Optional[List[str]] = None) -> Dict[str, Any]:
    days = [daily_risk(w, canopy_closed) for w in weather]
    summary = []
    for d in DISEASES:
        series = [x[d.key] for x in days]
        peak = max(series, default=0.0)
        summary.append({"key": d.key, "disease": d.name, "pathogen": d.pathogen, "peak": peak,
                        "level": level(peak), "high_days": sum(v >= 0.7 for v in series),
                        "first_high_day": next((i + 1 for i, v in enumerate(series) if v >= 0.7), None),
                        "daily": series, "advice": d.advice})
    return {"days": len(days), "dates": dates, "diseases": summary,
            "wetness_source": "hourly" if weather and "wet_hours" in weather[0] else "estimated from daily humidity"}


def with_wetness(w: Dict[str, Any]) -> Dict[str, Any]:
    """Fill wet_hours / wet_hours_95 / wet_temp from daily values when hourly data were not available."""
    if "wet_hours" in w and "wet_temp" in w:
        return w
    rh = float(w.get("humidity", 80.0))
    rain = float(w.get("precipitation", 0.0))
    # Daily mean RH -> hours above 90 %: humid tropical nights saturate first; a rough
    # fit of hourly to daily-mean humidity, plus wet hours from rain.
    wet = max(0.0, min(24.0, (rh - 70.0) / 25.0 * 16.0 + (4.0 if rain > 1.0 else 0.0)))
    wet95 = max(0.0, min(24.0, (rh - 78.0) / 20.0 * 12.0 + (3.0 if rain > 1.0 else 0.0)))
    return {**w, "wet_hours": round(wet, 1), "wet_hours_95": round(wet95, 1),
            "wet_temp": float(w.get("temperature", 27.0)) - 2.0}     # wet hours are mostly the cooler night


def wetness_from_hourly(times: List[str], temp: List[float], rh: List[float],
                        rain: List[float]) -> Dict[str, Dict[str, float]]:
    """Per date (YYYY-MM-DD): wet_hours, wet_hours_95 and the mean temperature of the wet hours."""
    out: Dict[str, Dict[str, Any]] = {}
    for t, tc, h, r in zip(times, temp, rh, rain):
        if tc is None or h is None:
            continue
        day = out.setdefault(t[:10], {"wet_hours": 0, "wet_hours_95": 0, "_t": [], "_all": []})
        day["_all"].append(tc)
        wet = h >= WET_RH or (r or 0.0) >= 0.1
        if wet:
            day["wet_hours"] += 1
            day["_t"].append(tc)
        if h >= VERY_WET_RH or (r or 0.0) >= 0.1:
            day["wet_hours_95"] += 1
    for v in out.values():
        temps = v.pop("_t") or v["_all"]
        v.pop("_all")
        v["wet_temp"] = round(sum(temps) / len(temps), 2) if temps else 25.0
    return out
