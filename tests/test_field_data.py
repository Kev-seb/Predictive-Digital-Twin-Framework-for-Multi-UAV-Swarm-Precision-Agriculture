"""Improvement 1: radiometric calibration, ground-truth measurements and IoT sensors."""
import numpy as np
import pytest

from src.core import radiometric as rc
from src.twin_core import DigitalTwin, FieldGrid
from src.twin_core import ground_truth as gt

LAT, LON = 10.79, 79.14


@pytest.fixture
def twin(tmp_path):
    return DigitalTwin.load_or_create("gt", tmp_path, grid=FieldGrid.centered_on(LAT, LON, rows=20, cols=20, cell_size_m=5.0))


class _Img:
    def __init__(self, bands):
        self.bands, self.valid_mask = bands, np.ones(bands["nir"].shape, bool)


def test_single_panel_recovers_true_reflectance():
    true = {"green": 0.08, "red": 0.05, "red_edge": 0.25, "nir": 0.45}
    gain = {"green": 0.5, "red": 0.42, "red_edge": 0.47, "nir": 0.6}                    # camera + sunlight
    img = _Img({b: np.full((50, 50), true[b] / gain[b], np.float32) for b in rc.BANDS})
    for b in rc.BANDS:                                                                   # the panel in the corner
        img.bands[b][:10, :10] = 0.49 / gain[b]
    panel = rc.target_from_region(img.bands, (0, 0, 10, 10))
    rep = rc.calibrate_image(img, [rc.Target(panel, rc.DEFAULT_PANEL)])
    for b in rc.BANDS:
        assert float(np.median(img.bands[b][20:, 20:])) == pytest.approx(true[b], abs=1e-4)
    assert rep["ndvi_median_after"] == pytest.approx((0.45 - 0.05) / 0.5, abs=1e-3)


def test_two_targets_remove_haze_offset():
    dark = {b: 0.05 for b in rc.BANDS}
    bright = {b: 0.5 for b in rc.BANDS}
    # image value = (reflectance - offset) / gain  with an additive haze term
    to_img = lambda r: (r + 0.03) / 0.8                                                   # noqa: E731
    coef = rc.fit([rc.Target({b: to_img(0.05) for b in rc.BANDS}, dark),
                   rc.Target({b: to_img(0.5) for b in rc.BANDS}, bright)])
    for b in rc.BANDS:
        g, o = coef[b]
        assert g * to_img(0.3) + o == pytest.approx(0.3, abs=1e-6)


def test_measurement_conversions():
    assert gt.convert("spad", 35).value == pytest.approx(gt.N_SUFFICIENT)
    assert gt.convert("disease_ses", 0).value == 0 and gt.convert("disease_ses", 9).value == 0.75
    assert gt.convert("water_depth_cm", 6).value == pytest.approx(1.0)
    assert gt.convert("water_depth_cm", 0).value == pytest.approx(0.6)
    assert gt.convert("water_depth_cm", -15).value == pytest.approx(0.6 * 0.85)   # AWD threshold = stress onset
    assert gt.convert("yield_t_ha", 5) is None
    with pytest.raises(ValueError):
        gt.convert("ph", 6.5)


def test_ground_truth_corrects_the_twin_and_checks_yield(twin):
    from digital_twin_api import harvest_map_t_ha
    twin.state.mean["fungus"][:] = 0.01
    rows = [{"kind": "disease_ses", "value": 7, "zone_id": 5},
            {"kind": "water_depth_cm", "value": -20, "zone_id": 2},
            {"kind": "spad", "value": 25, "zone_id": 9},
            {"kind": "yield_t_ha", "value": 5.0, "zone_id": 1},
            {"kind": "spad", "value": 30}]                                               # no location: skipped
    out = gt.assimilate(twin, rows, harvest_map=harvest_map_t_ha)
    used = {u["kind"]: u for u in out["assimilated"]}
    assert used["disease_ses"]["twin_after"] > 0.2 > used["disease_ses"]["twin_before"]
    assert used["water_depth_cm"]["twin_after"] < used["water_depth_cm"]["twin_before"]
    assert len(out["skipped"]) == 1 and "lat/lon" in out["skipped"][0]["error"]
    yc = out["yield_check"]
    assert yc["n"] == 1 and yc["samples"][0]["predicted_t_ha"] > 0 and "rmse_t_ha" in yc


def test_api_sensors_assimilate_once_per_day(twin):
    from fastapi.testclient import TestClient
    from digital_twin_api import create_app
    with TestClient(create_app(twin)) as c:
        assert c.post("/sensors/reading", json={"sensor_id": "x", "value": 1}).status_code == 404
        r = c.post("/sensors/register", json={"sensor_id": "tube-1", "kind": "water_depth_cm", "zone_id": 3}).json()
        cell = (r["row"], r["col"])
        before = float(twin.state.mean["moisture"][cell])
        first = c.post("/sensors/reading", json={"sensor_id": "tube-1", "value": -40}).json()
        second = c.post("/sensors/reading", json={"sensor_id": "tube-1", "value": -40}).json()
        assert first["assimilated"] and not second["assimilated"]
        assert float(twin.state.mean["moisture"][cell]) < before
        lst = c.get("/sensors").json()["sensors"]
        assert lst[0]["sensor_id"] == "tube-1" and len(lst[0]["readings"]) == 2
        gtr = c.post("/twin/ground-truth", json={"rows": [{"kind": "disease_ses", "value": 5, "zone_id": 1}]}).json()
        assert len(gtr["assimilated"]) == 1
        assert c.get("/twin/ground-truth").json()["rows"][0]["kind"] == "disease_ses"


def test_spreading_reaches_unobserved_cells_next_to_the_image(twin):
    twin.state.mean["ndvi"][:] = 0.5
    twin.state.var["ndvi"][:] = 0.01
    obs = np.full((20, 20), np.nan)
    obs[:, :10] = 0.7                                                    # west half seen, much greener
    twin.observe_grid("ndvi", obs, source="multispectral", obs_var=0.0009)
    x = twin.state.mean["ndvi"]
    assert x[:, 9].mean() > 0.65                                          # observed
    assert x[:, 10].mean() > x[:, 12].mean() > x[:, 16].mean() > 0.499   # decays with distance (5 m cells)
    assert x[:, 19].mean() == pytest.approx(0.5, abs=0.005)               # far away: untouched
    twin.state.mean["moisture"][:] = 0.5
    m = np.full((20, 20), np.nan); m[:, :10] = 0.8
    twin.observe_grid("moisture", m, source="multispectral", obs_var=0.0025)
    assert twin.state.mean["moisture"][:, 10:].max() == pytest.approx(0.5, abs=1e-6)   # moisture not spread


def test_sentinel2_scene_masks_clouds_and_removes_bias(twin):
    from src.twin_core import sentinel2 as s2
    twin.state.mean["ndvi"][:] = 0.6
    twin.state.var["ndvi"][:] = 0.001
    item = {"id": "S2X_TEST", "datetime": "2026-12-01T05:00:00Z",
            "red": {"href": "red", "scale": 1e-4, "offset": -0.1}, "nir": {"href": "nir", "scale": 1e-4, "offset": -0.1},
            "scl": {"href": "scl"}}
    def sampler(href, grid):
        a = np.zeros((grid.rows, grid.cols))
        if href == "scl":
            a[:] = 4; a[:5, :] = 9                                       # top rows: cloud
        elif href == "red":
            a[:] = 1000 + 400                                            # with the +1000 offset: 0.04
        else:
            a[:] = 1000 + 3600                                           # 0.36 -> NDVI 0.8
        return a
    sc = s2.scene_ndvi(item, twin.state.grid, sampler)
    assert sc["offset_applied"] and sc["clear_fraction"] == pytest.approx(0.75)
    assert np.isnan(sc["ndvi"][:5]).all() and sc["ndvi"][10, 10] == pytest.approx(0.8)
    bias = {}
    out = s2.assimilate_scene(twin, sc, bias)
    assert out["assimilated"] and out["bias_removed"] == pytest.approx(0.2, abs=1e-6)
    assert twin.state.mean["ndvi"][10, 10] == pytest.approx(0.6, abs=0.01)   # a pure bias moves nothing
    found = s2.latest_clear(twin.state.grid, sampler=sampler, searcher=lambda *a, **k: [item])
    assert found["scene"]["id"] == "S2X_TEST"
