"""Improvement 7: village-scale disease spread and measured canopy height."""
import io
import math

import numpy as np
import pytest

from src.spatial import canopy_height as chm
from src.twin_core import DigitalTwin, FieldGrid
from src.twin_core import region as rg

LAT, LON = 10.79, 79.14
M_LAT = 1 / 110_540.0      # degrees per metre north


def _f(fid, dn_m=0.0, de_m=0.0, severity=None, risk="high"):
    lon = LON + de_m / (111_320.0 * math.cos(math.radians(LAT)))
    return rg.RegionField(id=fid, name=fid, lat=LAT + dn_m * M_LAT, lon=lon, area_ha=1.0,
                          severity=severity, weather_risk=risk)


def test_reference_neighbour_is_one_and_wind_carries_spores_downwind():
    src = _f("src", severity=0.1)
    north_wind = [{"wind_direction": 0.0, "wind_speed": 20.0}]                # blows FROM the north
    calm = [{"wind_direction": None, "wind_speed": 0.0}]
    south_500, north_500 = _f("s", dn_m=-500), _f("n", dn_m=500)
    assert rg.pressure(south_500, [src], calm)["index"] == pytest.approx(1.0, rel=0.01)
    down = rg.pressure(south_500, [src], north_wind)["index"]
    up = rg.pressure(north_500, [src], north_wind)["index"]
    assert down > 1.5 and up < 0.2
    assert rg.pressure(_f("far", dn_m=-2000), [src], north_wind)["index"] < down / 10
    # wind redistributes spores, it does not create them: mean weight over directions ~ 1
    mean_w = np.mean([rg.wind_weight(b, 0.0, 20.0) for b in np.arange(0, 360, 1.0)])
    assert mean_w == pytest.approx(1.0, rel=0.01)


def test_warning_needs_spores_and_infection_weather():
    src = _f("src", severity=0.3)
    wind = [{"wind_direction": 0.0, "wind_speed": 15.0}]
    rows = {r["id"]: r for r in rg.warnings([src, _f("down", dn_m=-300)], wind)}
    assert rows["down"]["warning"] and "N" in rows["down"]["message"]
    assert rows["down"]["contributors"][0]["direction_from"] == "N"
    rows = {r["id"]: r for r in rg.warnings([src, _f("down", dn_m=-300, risk="low")], wind)}
    assert not rows["down"]["warning"] and rows["down"]["spore_level"] != "low"
    assert not rows["src"]["warning"]                                        # no other source near it


def test_region_store_round_trip(tmp_path):
    st = rg.RegionStore(tmp_path / "r.json")
    f = st.upsert("Murugan farm", LAT, LON, 2.0, 0.2)
    assert st.upsert("murugan FARM", LAT, LON, 2.0, 0.4).id == f.id               # same field, updated
    again = rg.RegionStore(tmp_path / "r.json")
    assert again.fields[f.id].severity == 0.4
    with pytest.raises(ValueError):
        st.upsert("x", LAT, LON, 1.0, 1.5)
    assert again.remove(f.id) and not rg.RegionStore(tmp_path / "r.json").fields


def _dsm(h=200, w=200, crop=0.9, lodged=True):
    """Tilted levelled ground (0.3 % slope) + 0.9 m crop, with bunds/gaps showing ground every 20 px."""
    rr, cc = np.mgrid[0:h, 0:w]
    ground = 50.0 + 0.003 * cc * 0.05 + 0.001 * rr * 0.05
    canopy = np.full((h, w), crop, np.float32)
    canopy[::20, :] = 0.0
    canopy[:, ::20] = 0.0
    if lodged:
        canopy[120:160, 120:160] = np.where(canopy[120:160, 120:160] > 0, 0.25, 0.0)
    dsm = (ground + canopy).astype(np.float32)
    dsm[5, 5] = 80.0                                                          # a photogrammetry spike
    return dsm, ground.astype(np.float32)


def test_canopy_height_from_dsm_with_and_without_dtm():
    dsm, ground = _dsm()
    for dtm in (ground, None):
        h, rep = chm.canopy_height(dsm, dtm, pixel_m=0.05)
        assert rep["spikes_removed"] == 1
        assert np.nanpercentile(h, 90) == pytest.approx(0.9, abs=0.05)
    grid = chm.to_grid(h, 10, 10)
    assert grid[1, 1] == pytest.approx(0.9, abs=0.05) and grid[7, 7] == pytest.approx(0.25, abs=0.05)
    a = chm.assess(grid, "Flowering")
    assert a["vs_expected"] == "as expected" and a["lodging_cells"] >= 4 and a["lodging_mask"][7, 7]
    assert chm.assess(grid, "Vegetative")["lodging_cells"] == 0                # too early to lodge


def _write_dsm(path, arr):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs="EPSG:32644", transform=from_origin(400000, 1190000, 0.05, 0.05),
                       nodata=-9999) as dst:
        dst.write(arr, 1)


def test_api_region_and_canopy_height(tmp_path):
    from fastapi.testclient import TestClient
    from digital_twin_api import create_app
    twin = DigitalTwin.load_or_create("rg", tmp_path / "twin", grid=FieldGrid.centered_on(LAT, LON, 20, 20, 5.0))
    with TestClient(create_app(twin)) as c:
        r = c.post("/region/fields", json={"name": "Neighbour", "lat": LAT + 300 * M_LAT, "lon": LON,
                                           "area_ha": 2, "severity": 0.3})
        assert r.status_code == 200
        assert c.post("/region/fields", json={"name": "Bad", "lat": LAT, "lon": LON, "severity": 2}).status_code == 422
        v = c.get("/region", params={"weather_source": "synthetic", "include_saved": False}).json()
        names = {f["name"] for f in v["fields"]}
        assert "Neighbour" in names and any(f["source"] == "live twin" for f in v["fields"])
        assert len(v["wind"]) == 3 and v["model"]["calibrated"] is False
        live = next(f for f in v["fields"] if f["source"] == "live twin")
        assert live["spore_pressure"] > 0 and live["contributors"][0]["from"] == "Neighbour"

        dsm, _ = _dsm()
        _write_dsm(tmp_path / "dsm.tif", dsm)
        with open(tmp_path / "dsm.tif", "rb") as fh:
            r = c.post("/twin/canopy-height", files={"dsm": ("dsm.tif", fh, "image/tiff")})
        assert r.status_code == 200, r.text
        assert r.json()["p95_m"] == pytest.approx(0.9, abs=0.05) and len(r.json()["height_m"]) == 20
        frame = c.get("/ue5/frame").json()["field"]
        assert len(frame["canopy_height_m"]) == len(frame["ndvi"]) and max(frame["canopy_height_m"]) > 0.8
        assert c.get("/twin/canopy-height").json()["available"]
        bad = c.post("/twin/canopy-height", files={"dsm": ("x.tif", io.BytesIO(b"not a tiff"), "image/tiff")})
        assert bad.status_code == 400
