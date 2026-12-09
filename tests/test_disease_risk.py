"""Improvement 3: leaf-wetness disease models (blast, brown spot, sheath blight)."""
import numpy as np
import pytest

from src.twin_core import disease_risk as dr

BLAST = dr.DISEASES[0]


def test_temperature_response_peaks_at_optimum_and_is_zero_outside():
    assert dr.temperature_response(BLAST, BLAST.t_opt) == pytest.approx(1.0)
    assert dr.temperature_response(BLAST, BLAST.t_min) == 0 == dr.temperature_response(BLAST, BLAST.t_max)
    assert dr.temperature_response(BLAST, 22) < 1 and dr.temperature_response(BLAST, 30) < 1


def test_infection_needs_enough_wet_hours():
    assert dr.infection_index(BLAST, BLAST.w_min_h, BLAST.t_opt) == pytest.approx(1.0)
    assert dr.infection_index(BLAST, BLAST.w_min_h / 2, BLAST.t_opt) == pytest.approx(0.5)
    assert dr.infection_index(BLAST, 24, 12) == 0                         # too cold
    assert dr.infection_index(BLAST, 8, 21) < dr.infection_index(BLAST, 8, 25)


def test_hourly_weather_to_wetness():
    times = [f"2026-12-0{d}T{h:02d}:00" for d in (1, 2) for h in range(24)]
    rh = ([96] * 10 + [70] * 14) + ([80] * 24)
    temp = ([22] * 10 + [31] * 14) + ([30] * 24)
    rain = [0.0] * 30 + [2.0] + [0.0] * 17
    w = dr.wetness_from_hourly(times, temp, rh, rain)
    assert w["2026-12-01"]["wet_hours"] == 10 and w["2026-12-01"]["wet_hours_95"] == 10
    assert w["2026-12-01"]["wet_temp"] == pytest.approx(22)
    assert w["2026-12-02"]["wet_hours"] == 1


def test_outlook_ranks_diseases_and_sheath_blight_needs_a_closed_canopy():
    humid_warm = [{"wet_hours": 14, "wet_hours_95": 12, "wet_temp": 29.0}] * 5
    o = dr.outlook(humid_warm, canopy_closed=True)
    by = {d["key"]: d for d in o["diseases"]}
    assert by["sheath_blight"]["level"] == "high" and by["sheath_blight"]["first_high_day"] == 1
    open_canopy = {d["key"]: d for d in dr.outlook(humid_warm, canopy_closed=False)["diseases"]}
    assert open_canopy["sheath_blight"]["peak"] < by["sheath_blight"]["peak"]
    dry = dr.outlook([{"wet_hours": 1, "wet_hours_95": 0, "wet_temp": 30.0}] * 5)
    assert all(d["level"] == "low" for d in dry["diseases"])
    est = dr.with_wetness({"humidity": 92, "temperature": 27, "precipitation": 5})
    assert est["wet_hours"] > 12


def test_paddy_model_can_run_on_leaf_wetness():
    from src.twin_core import DigitalTwin, FieldGrid, FieldState
    from src.twin_core.paddy_model import PaddyParams
    grid = FieldGrid.centered_on(10.79, 79.14, rows=10, cols=10, cell_size_m=5.0)

    def grow(driver, weather):
        st = FieldState.initial(grid, values={"fungus": 0.05}, seed=None, growth_stage="Vegetative")
        tw = DigitalTwin("w", state=st, params=PaddyParams(disease_driver=driver))
        tw.step(5, weather)
        return float(tw.state.mean["fungus"].mean())
    wet = {"temperature": 26.0, "humidity": 85.0, "wet_hours": 14, "wet_hours_95": 10, "wet_temp": 25.0}
    dry = {**wet, "wet_hours": 0, "wet_hours_95": 0}
    assert grow("wetness", wet) > grow("wetness", dry)
    assert grow("wetness", dry) <= 0.05 + 1e-3                            # no wetness, no infection
    assert grow("humidity", wet) > 0.05                                    # the default driver is unchanged


def test_api_disease_risk(tmp_path):
    from fastapi.testclient import TestClient
    from digital_twin_api import create_app
    from src.twin_core import DigitalTwin, FieldGrid
    twin = DigitalTwin.load_or_create("dr", tmp_path, grid=FieldGrid.centered_on(10.79, 79.14, 10, 10, 5.0))
    with TestClient(create_app(twin)) as c:
        r = c.get("/twin/disease-risk?days=5&weather_source=synthetic").json()
        assert r["days"] == 5 and {d["key"] for d in r["diseases"]} == {"blast", "brown_spot", "sheath_blight"}
        assert all(len(d["daily"]) == 5 and 0 <= d["peak"] <= 1 for d in r["diseases"])
