"""
weather_feed.py
---------------
Daily weather forcing for the twin.

Two sources share one output format (a list of per-day dicts accepted by
``DigitalTwin.step``):

* ``openmeteo``  live forecast via src/weather/openmeteo_client.py
* ``synthetic``  seeded monsoon-season generator for offline simulation

``get_weather(..., source="auto")`` tries Open-Meteo and falls back to the
synthetic generator, reporting which one was used.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.twin_core.twin import DEFAULT_WEATHER

Weather = Dict[str, float]


WIND_DIR = "winddirection_10m_dominant"     # where the wind blows FROM, degrees clockwise from north


def _circular_mean_deg(values) -> Optional[float]:
    v = [float(x) for x in values if x is not None]
    if not v:
        return None
    r = np.radians(v)
    return float(np.degrees(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))) % 360.0)


def _or_default(v, default):
    return default if v is None else v


def openmeteo_daily_to_twin(daily: Dict[str, List[Any]]) -> List[Weather]:
    """Convert ``fetch_daily_forecast`` output into twin weather dicts."""
    dates = daily.get("dates", [])

    def col(name: str, i: int, default: float) -> float:
        values = daily.get(name) or []
        v = values[i] if i < len(values) else None
        return float(v) if v is not None else default

    from src.twin_core.disease_risk import wetness_from_hourly
    hourly = daily.get("hourly") or {}
    wet = wetness_from_hourly(hourly.get("time", []), hourly.get("temperature_2m", []),
                              hourly.get("relative_humidity_2m", []), hourly.get("precipitation", []))         if hourly else {}
    out: List[Weather] = []
    for i in range(len(dates)):
        tmax = col("temperature_2m_max", i, DEFAULT_WEATHER["temperature"] + 4)
        tmin = col("temperature_2m_min", i, DEFAULT_WEATHER["temperature"] - 4)
        rh_max = col("relative_humidity_2m_max", i, DEFAULT_WEATHER["humidity"] + 10)
        rh_min = col("relative_humidity_2m_min", i, DEFAULT_WEATHER["humidity"] - 10)
        rain = col("precipitation_sum", i, 0.0)
        out.append({
            "temperature": round((tmax + tmin) / 2.0, 2),
            "humidity": round((rh_max + rh_min) / 2.0, 1),
            "precipitation": round(rain, 2),
            "wind_speed": round(col("windspeed_10m_max", i, DEFAULT_WEATHER["wind_speed"]), 1),
            "wind_direction": round(col(WIND_DIR, i, DEFAULT_WEATHER["wind_direction"]), 1),  # from, deg
            "precipitation_probability": 90.0 if rain > 1.0 else 15.0,
            "et0": round(col("et0_fao_evapotranspiration", i, 4.5), 2),
            **({k: v for k, v in wet[dates[i]].items()} if dates[i] in wet and len(
                [h for h in hourly.get("time", []) if h.startswith(dates[i])]) >= 20 else {}),
        })
    return out


def synthetic_weather(days: int, seed: Optional[int] = 0, start_day: int = 0) -> List[Weather]:
    """
    Plausible south-west/north-east monsoon weather for a Tamil Nadu paddy:
    warm, humid, with clustered rain spells. Deterministic for a given seed
    and ``start_day``, so a truth field and its twin can share a weather
    stream (or perturb it on purpose).
    """
    rng = np.random.default_rng(None if seed is None else seed + 7919 * start_day)
    out: List[Weather] = []
    wet = bool(rng.random() < 0.4)
    for _ in range(days):
        # Two-state Markov chain gives realistic multi-day rain spells.
        wet = rng.random() < (0.65 if wet else 0.25)
        rain = float(rng.gamma(1.6, 9.0)) if wet else 0.0
        temp = float(rng.normal(28.0 if wet else 30.5, 1.2))
        hum = float(np.clip(rng.normal(88.0 if wet else 74.0, 4.0), 45.0, 100.0))
        out.append({
            "temperature": round(temp, 2),
            "humidity": round(hum, 1),
            "precipitation": round(rain, 2),
            "wind_speed": round(float(np.clip(rng.normal(11.0, 4.0), 0.0, 40.0)), 1),
            "wind_direction": round(float(rng.normal(225.0, 30.0)) % 360.0, 1),
            "precipitation_probability": 85.0 if wet else 20.0,
        })
    return out


def _fetch_openmeteo_daily(lat: float, lon: float, days: int, timeout: float = 5.0) -> Dict[str, List[Any]]:
    """
    Single short request (no retry loop), so ``source="auto"`` falls back to
    synthetic weather quickly when offline. Uses the same variables as
    src/weather/openmeteo_client.py.
    """
    import requests

    from src.weather.openmeteo_client import BASE_URL, DAILY_VARS

    resp = requests.get(BASE_URL, timeout=timeout, params={
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(list(DAILY_VARS) + [WIND_DIR]),
        "hourly": "temperature_2m,relative_humidity_2m,precipitation",   # leaf wetness (disease_risk.py)
        "forecast_days": min(16, max(1, days)),
        "timezone": "auto",
    })
    resp.raise_for_status()
    js = resp.json()
    daily = js.get("daily", {})
    return {"dates": daily.get("time", []), **{v: daily.get(v, []) for v in list(DAILY_VARS) + [WIND_DIR]},
            "hourly": js.get("hourly", {})}


def get_weather(
    lat: float,
    lon: float,
    days: int,
    source: str = "auto",
    seed: Optional[int] = 0,
    start_day: int = 0,
) -> Tuple[List[Weather], str]:
    """Return (per-day weather, source actually used)."""
    if source not in ("auto", "openmeteo", "synthetic"):
        raise ValueError(f"Unknown weather source '{source}'")
    if source in ("auto", "openmeteo"):
        try:
            # One 16-day forecast per place per hour; simulated day N uses forecast day N, so a
            # multi-day simulation sees the real weather sequence instead of "tomorrow" every day.
            weather = openmeteo_daily_to_twin(_cached_forecast(lat, lon))
            first = max(0, start_day - 1)
            if weather and first < len(weather):
                weather = weather[first:first + days]
                while len(weather) < days:
                    weather.append(weather[-1])
                return weather[:days], "openmeteo"
        except Exception:
            if source == "openmeteo":
                raise
    return synthetic_weather(days, seed=seed, start_day=start_day), "synthetic"


_FORECAST_CACHE: Dict[Tuple[float, float, int], Dict[str, List[Any]]] = {}


def _cached_forecast(lat: float, lon: float) -> Dict[str, List[Any]]:
    """The 16-day Open-Meteo forecast for a place, fetched at most once an hour."""
    import time
    key = (round(lat, 3), round(lon, 3), int(time.time() // 3600))
    if key not in _FORECAST_CACHE:
        if len(_FORECAST_CACHE) > 32:
            _FORECAST_CACHE.clear()
        _FORECAST_CACHE[key] = _fetch_openmeteo_daily(lat, lon, 16)
    return _FORECAST_CACHE[key]


# ------------------------------------------------------------------ ensembles
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
ENSEMBLE_MODEL = "ecmwf_ifs025"        # ECMWF IFS ensemble, 51 members, 15 days
_ENSEMBLE_CACHE: Dict[Tuple[float, float, int], List[List[Weather]]] = {}


def _ensemble_daily(hourly: Dict[str, List[Any]]) -> List[List[Weather]]:
    """Hourly ensemble output -> one per-day weather list per member."""
    from src.twin_core.disease_risk import wetness_from_hourly
    times = hourly.get("time", [])
    members = sorted({k.split("_member")[1] for k in hourly if "_member" in k} | {"00"})
    dates = sorted({t[:10] for t in times})
    out = []
    for m in members:
        def col(var):
            key = var if m == "00" else f"{var}_member{m}"
            return hourly.get(key) or []
        temp, rh, rain, wind = col("temperature_2m"), col("relative_humidity_2m"), col("precipitation"), col("wind_speed_10m")
        wdir = col("wind_direction_10m")
        if not temp:
            continue
        wet = wetness_from_hourly(times, temp, rh, rain)
        days = []
        for d in dates:
            idx = [i for i, t in enumerate(times) if t.startswith(d) and i < len(temp) and temp[i] is not None]
            if len(idx) < 20:
                continue
            mean = lambda a: float(np.mean([a[i] for i in idx if i < len(a) and a[i] is not None] or [0.0]))  # noqa: E731
            days.append({"temperature": round(mean(temp), 2), "humidity": round(mean(rh), 1),
                         "precipitation": round(float(sum((rain[i] or 0.0) for i in idx if i < len(rain))), 2),
                         "wind_speed": round(float(max((wind[i] or 0.0) for i in idx if i < len(wind))), 1),
                         "wind_direction": round(_or_default(_circular_mean_deg(
                             [wdir[i] for i in idx if i < len(wdir)]), DEFAULT_WEATHER["wind_direction"]), 1),
                         **wet.get(d, {})})
        if days:
            out.append(days)
    return out


def get_ensemble(lat: float, lon: float, days: int, members: int = 8, source: str = "auto",
                 seed: int = 0, start_day: int = 0) -> Tuple[List[List[Weather]], str]:
    """
    ``members`` plausible weather futures (each a per-day list), spread evenly over
    the ECMWF ensemble; the synthetic generator with different seeds when offline
    or for the simulated field.
    """
    if source in ("auto", "openmeteo"):
        try:
            import time
            import requests
            key = (round(lat, 3), round(lon, 3), int(time.time() // 3600))
            if key not in _ENSEMBLE_CACHE:
                r = requests.get(ENSEMBLE_URL, timeout=15, params={
                    "latitude": lat, "longitude": lon, "models": ENSEMBLE_MODEL, "forecast_days": 15,
                    "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
                    "timezone": "auto"})
                r.raise_for_status()
                if len(_ENSEMBLE_CACHE) > 16:
                    _ENSEMBLE_CACHE.clear()
                _ENSEMBLE_CACHE[key] = _ensemble_daily(r.json().get("hourly", {}))
            all_m = _ENSEMBLE_CACHE[key]
            if all_m:
                pick = [all_m[int(i)] for i in np.linspace(0, len(all_m) - 1, min(members, len(all_m)))]
                first = max(0, start_day - 1)
                out = []
                for m in pick:
                    w = m[first:first + days] or m[-1:]
                    while len(w) < days:
                        w = w + [w[-1]]
                    out.append(w[:days])
                return out, f"openmeteo-ensemble ({ENSEMBLE_MODEL}, {len(all_m)} members)"
        except Exception:
            if source == "openmeteo":
                raise
    return [synthetic_weather(days, seed=seed + 101 * k, start_day=start_day) for k in range(members)], "synthetic ensemble"
