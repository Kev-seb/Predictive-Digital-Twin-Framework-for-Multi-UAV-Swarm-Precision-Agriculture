"""Improvement 4: ensemble weather, CVaR risk, AWD irrigation and the season plan."""
import numpy as np
import pytest

from src.twin_core import DigitalTwin, FieldGrid
from src.twin_core import season, water
from src.twin_core.decisions import spray_options
from src.twin_core.weather_feed import _ensemble_daily, get_ensemble

DRY = {"temperature": 31.0, "humidity": 70.0, "precipitation": 0.0, "wind_speed": 6.0}


@pytest.fixture
def twin(tmp_path):
    return DigitalTwin.load_or_create("plan", tmp_path, grid=FieldGrid.centered_on(10.79, 79.14, 20, 20, 5.0))


def _harvest(t):
    from digital_twin_api import expected_harvest_t_ha
    return expected_harvest_t_ha(t)


def test_ensemble_hourly_to_daily_members():
    times = [f"2026-12-0{d}T{h:02d}:00" for d in (1, 2) for h in range(24)]
    hourly = {"time": times, "temperature_2m": [25.0] * 48, "relative_humidity_2m": [95.0] * 48,
              "precipitation": [0.5] * 48, "wind_speed_10m": [10.0] * 48,
              "temperature_2m_member01": [30.0] * 48, "relative_humidity_2m_member01": [60.0] * 48,
              "precipitation_member01": [0.0] * 48, "wind_speed_10m_member01": [20.0] * 48}
    m = _ensemble_daily(hourly)
    assert len(m) == 2 and len(m[0]) == 2
    assert m[0][0]["precipitation"] == pytest.approx(12.0) and m[0][0]["wet_hours"] == 24
    assert m[1][0]["precipitation"] == 0 and m[1][0]["wet_hours"] == 0 and m[1][0]["wind_speed"] == 20
    syn, src = get_ensemble(10.0, 78.0, 5, members=3, source="synthetic")
    assert src == "synthetic ensemble" and len(syn) == 3 and syn[0] != syn[1]


def test_cvar_and_risk_averse_choice(twin):
    m = twin.zone_labels == 5
    twin.state.mean["fungus"][m] = 0.35
    twin.state.var["fungus"][m] = 0.004
    members = [[DRY] * 14, [dict(DRY, humidity=93.0)] * 14, [dict(DRY, precipitation=20.0)] * 14]
    res = spray_options(twin, _harvest, [DRY] * 14, samples=3, horizon_days=10, weather_members=members,
                        risk="averse")
    now = next(o for o in res["options"] if o["option"] == "spray tomorrow")
    assert now["gain_rs_cvar20"] <= now["gain_rs"] and res["risk"] == "averse" and res["weather_members"] == 3
    rainy = spray_options(twin, _harvest, [DRY] * 14, samples=3, horizon_days=10,
                          weather_members=[[dict(DRY, precipitation=20.0)] * 14] * 3)
    assert not next(o for o in rainy["options"] if o["option"] == "spray tomorrow")["feasible"]


def test_awd_saves_water_and_flags_zones(twin):
    out = water.compare(twin, [DRY] * 21, _harvest, horizon_days=21)
    assert out["continuous"]["irrigation_mm"] > 0
    assert out["awd"]["irrigation_mm"] < out["continuous"]["irrigation_mm"] and out["water_saved_pct"] > 0
    assert abs(out["awd"]["harvest_t_ha"] - out["continuous"]["harvest_t_ha"]) < 0.5
    assert any(z["next_irrigation_day"] for z in out["zones"])
    lvl = water.water_level_cm(twin.state)
    assert lvl.shape == twin.state.grid.shape


def test_season_plan_respects_limits(twin):
    from src.twin_core.paddy_model import ndvi_potential
    twin.state.scalars["gdd"] = 400.0
    twin.state.mean["ndvi"][:] = ndvi_potential(twin.params, 400.0)
    m = twin.zone_labels == 5
    twin.state.mean["fungus"][m] = 0.4
    twin.state.var["fungus"][m] = 0.004
    p = season.plan(twin, _harvest, members=[[dict(DRY, humidity=92.0)] * 15], max_weeks=6, samples=1)
    acts = [w["action"] for w in p["weeks"]]
    sprays = [w["day"] for w in p["weeks"] if "spray" in w["action"]]
    assert len(p["weeks"]) == 6 and sum("spray" in a for a in acts) <= season.MAX_SPRAYS
    assert all(b - a >= season.MIN_SPRAY_GAP_DAYS for a, b in zip(sprays, sprays[1:]))
    assert sum("nitrogen" in a for a in acts) <= season.MAX_N_SPLITS
    assert "spray" in acts[0]                                   # an outbreak now: treat it now
    twin.state.scalars["gdd"] = twin.params.gdd_harvest
    assert season.plan(twin, _harvest)["weeks"] == []


def test_api_planning_endpoints(twin):
    from fastapi.testclient import TestClient
    from digital_twin_api import create_app
    with TestClient(create_app(twin)) as c:
        r = c.post("/twin/irrigation-plan", json={"horizon_days": 7, "weather_source": "synthetic"})
        assert r.status_code == 200 and "water_saved_pct" in r.json()
        r = c.post("/twin/season-plan", json={"max_weeks": 2, "samples": 1, "weather_source": "synthetic"})
        assert r.status_code == 200
        r = c.post("/twin/spray-decision", json={"samples": 2, "horizon_days": 5, "weather_source": "synthetic",
                                                 "risk": "averse"})
        assert r.status_code == 200 and r.json()["risk"] == "averse"
