"""Improvement 6: as-applied spray logs back into the twin."""
import numpy as np
import pytest

from src.twin_core import DigitalTwin, FieldGrid
from src.twin_core import as_applied as aa


@pytest.fixture
def twin(tmp_path):
    return DigitalTwin.load_or_create("aa", tmp_path, grid=FieldGrid.centered_on(10.79, 79.14, 20, 20, 5.0))


def _log_over_zone(twin, zone, pump=True, rate=None):
    rows, cols = np.nonzero(twin.zone_labels == zone)
    lines = ["lat,lon," + ("rate_l_ha" if rate is not None else "pump")]
    for r, c in zip(rows, cols):
        lat, lon = twin.state.grid.cell_center_latlon(int(r), int(c))
        lines.append(f"{lat},{lon},{rate if rate is not None else int(pump)}")
    return "\n".join(lines)


def test_csv_log_to_coverage_and_comparison(twin):
    fixes = aa.read_csv(_log_over_zone(twin, 5))
    cov = aa.coverage_map(fixes, twin.state.grid, swath_m=5.0)
    z5 = twin.zone_labels == 5
    assert cov[z5].min() == pytest.approx(1.0) and cov[~z5].max() <= 1.0
    rep = aa.compare(cov, twin.zone_labels, [5, 6])
    assert rep["target_covered_pct"] == pytest.approx(50.0, abs=1) and rep["missed_cells"] == int((twin.zone_labels == 6).sum())
    half = aa.coverage_map(aa.read_csv(_log_over_zone(twin, 5, rate=12.5)), twin.state.grid)
    assert half[z5].mean() == pytest.approx(0.5)
    off = aa.coverage_map(aa.read_csv(_log_over_zone(twin, 5, pump=False)), twin.state.grid)
    assert off.max() == 0
    with pytest.raises(ValueError):
        aa.read_csv("x,y\n1,2")


def test_twin_applies_spray_only_where_it_landed(twin):
    twin.state.mean["fungus"][:] = 0.3
    cov = aa.coverage_map(aa.read_csv(_log_over_zone(twin, 5)), twin.state.grid)
    twin.step(days=1, interventions=[aa.intervention(cov)])
    z5 = twin.zone_labels == 5
    assert twin.state.mean["fungus"][z5].mean() < 0.15 < twin.state.mean["fungus"][~z5 & (cov == 0)].mean()


def test_api_upload_spray_log(twin):
    from fastapi.testclient import TestClient
    from digital_twin_api import create_app
    with TestClient(create_app(twin)) as c:
        r = c.post("/twin/as-applied?apply_now=true",
                   files={"file": ("log.csv", _log_over_zone(twin, 3).encode(), "text/csv")})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["sprayed_cells"] > 0 and j["applied"].startswith("now")
        assert c.post("/twin/as-applied", files={"file": ("bad.csv", b"a,b\n1,2", "text/csv")}).status_code == 400


def _write_tif(path, value_scale=1.0):
    import rasterio
    from rasterio.transform import from_origin
    rng = np.random.default_rng(0)
    h = w = 32
    bands = np.stack([np.full((h, w), 0.08), np.full((h, w), 0.05),
                      np.full((h, w), 0.20), 0.45 + 0.02 * rng.random((h, w))]).astype("float32") * value_scale
    bands[:, :4, :4] = 0.49 * value_scale                       # a grey panel in the corner
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=4, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(79.14, 10.79, 2e-5, 2e-5)) as dst:
        dst.write(bands)


def test_auto_ingest_sends_each_new_flight_once(tmp_path):
    from scripts import auto_ingest as ai
    _write_tif(tmp_path / "flight_01.tif")
    sent = []

    def fake_push(img, name, geo, stage, mode="new"):
        sent.append((name, geo, mode, float(np.nanmean(img.bands["nir"]))))
        return True, "assimilated"

    done = ai.run_once(tmp_path, "North paddy", stable_wait_s=0, push=fake_push)
    assert len(done) == 1 and done[0]["ok"] and sent[0][2] == "update"
    assert sent[0][1] == pytest.approx((10.79 - 32e-5, 79.14 + 32e-5), abs=1e-6)
    assert ai.run_once(tmp_path, "North paddy", stable_wait_s=0, push=fake_push) == []   # remembered
    # a darker flight with the panel in view: calibration rescales it back to true reflectance
    _write_tif(tmp_path / "flight_02.tif", value_scale=0.5)
    done = ai.run_once(tmp_path, "North paddy", stable_wait_s=0, push=fake_push,
                       panel_box=(0, 0, 4, 4), panel_reflectance=0.49)
    assert len(done) == 1 and done[0]["calibration"] is not None
    assert sent[1][3] == pytest.approx(sent[0][3], rel=0.05)


def test_auto_ingest_retries_when_api_is_down(tmp_path):
    from scripts import auto_ingest as ai
    _write_tif(tmp_path / "f.tif")
    down = lambda *a, **k: (False, "The live twin is not running, so ...")
    assert ai.run_once(tmp_path, "x", stable_wait_s=0, push=down) == []
    assert ai.run_once(tmp_path, "x", stable_wait_s=0, push=lambda *a, **k: (True, "ok"))[0]["ok"]
