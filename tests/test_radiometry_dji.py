"""DJI sunlight-sensor calibration, the NDVI-curve fit guard, and routine nitrogen."""
import dataclasses

import numpy as np
import pytest

from src.core import dji_radiometry as dr


def _xmp(band, gain=2.0, exp_us=2000.0, sga=1.0, irr=1000.0):
    return (f'<x:xmpmeta><rdf:Description drone-dji:BandName="{band}" drone-dji:BlackLevel="3200" '
            f'drone-dji:CalibratedOpticalCenterX="50" drone-dji:CalibratedOpticalCenterY="40" '
            f'drone-dji:SensorGain="{gain}" drone-dji:ExposureTime="{exp_us}" '
            f'drone-dji:SensorGainAdjustment="{sga}" drone-dji:Irradiance="{irr}">'
            '<drone-dji:VignettingData>0.001, 0, 0, 0, 0, 0</drone-dji:VignettingData>'
            '</rdf:Description></x:xmpmeta>').encode()


def test_reads_tags_in_attribute_and_element_form(tmp_path):
    p = tmp_path / "img_MS_R.TIF"
    p.write_bytes(b"II*\x00" + b"\x00" * 64 + _xmp("Red", sga=0.55, irr=4300.98))
    m = dr.read_meta(p)
    assert m["SensorGainAdjustment"] == 0.55 and m["Irradiance"] == pytest.approx(4300.98)
    assert m["VignettingData"][0] == 0.001 and len(m["VignettingData"]) == 6
    q = tmp_path / "plain.TIF"
    q.write_bytes(b"II*\x00no xmp here")
    assert dr.read_meta(q) is None


def test_ndvi_independent_of_exposure_gain_and_sunlight(tmp_path):
    """The same surface photographed at different settings / sunlight gives the same NDVI."""
    rho_red, rho_nir = 0.05, 0.45
    shape = (80, 100)
    out = []
    for gain, exp_us, sun in ((2.0, 2000.0, 1.0), (6.5, 500.0, 0.4)):
        metas = {}
        for band, rho, sga in (("Red", rho_red, 0.6), ("NIR", rho_nir, 1.4)):
            irr = 1000.0 * sun
            p = tmp_path / f"{band}_{gain}.TIF"
            p.write_bytes(_xmp(band, gain, exp_us, sga, irr))
            metas[band] = dr.read_meta(p)
            v = dr.vignetting(shape, metas[band])
            # forward model: DN = black + rho * irr / sga * gain * t / vignetting  (k = 1e4 for scale)
            dn = 3200 + 1e4 * rho * irr / sga * gain * exp_us / 1e6 / v
            metas[band + "_dn"] = dn
        r = dr.relative_reflectance(metas["Red_dn"], metas["Red"])
        n = dr.relative_reflectance(metas["NIR_dn"], metas["NIR"])
        out.append(float(np.median((n - r) / (n + r))))
        raw = (metas["NIR_dn"] - metas["Red_dn"]) / (metas["NIR_dn"] + metas["Red_dn"])
    expected = (rho_nir - rho_red) / (rho_nir + rho_red)
    assert out[0] == pytest.approx(expected, abs=1e-3) and out[1] == pytest.approx(expected, abs=1e-3)
    assert abs(float(np.median(raw)) - expected) > 0.1          # raw DN NDVI is wrong


def test_ndvi_fit_holds_start_value_without_early_flights():
    from src.twin_core.calibration import fit_ndvi_curve
    from src.twin_core.paddy_model import PaddyParams, ndvi_potential
    truth = dataclasses.replace(PaddyParams(), ndvi_max=0.9, ndvi_rise_mid_gdd=350.0, ndvi_mature=0.55)
    late = [(g, ndvi_potential(truth, g)) for g in (600, 900, 1200, 1500, 1800, 2100)]
    p, rep = fit_ndvi_curve(late, PaddyParams())
    assert rep["held"] == ["ndvi_min"] and p.ndvi_min == PaddyParams().ndvi_min
    assert p.ndvi_max == pytest.approx(0.9, abs=0.03)
    early = [(g, ndvi_potential(truth, g)) for g in (50, 200, 400, 600, 900, 1500, 2100)]
    assert fit_ndvi_curve(early, PaddyParams())[1]["held"] == []


def test_routine_nitrogen_keeps_the_crop_fed():
    from src.twin_core import DigitalTwin, FieldGrid
    from src.twin_core.paddy_model import ROUTINE_N_GDD, PaddyParams
    from src.twin_core.weather_feed import synthetic_weather
    w = synthetic_weather(90, seed=1)
    n = {}
    for routine in ([], list(ROUTINE_N_GDD)):
        t = DigitalTwin("n", grid=FieldGrid.centered_on(16.44, 80.70, 10, 10, 5.0), storage_dir=None,
                        params=dataclasses.replace(PaddyParams(), routine_n_gdd=routine))
        t.state.scalars.update(gdd=0.0, routine_n_done=0)
        t.step(90, w)
        n[bool(routine)] = (float(np.mean(t.state.mean["nitrogen"])), t.state.scalars.get("routine_n_done", 0))
    assert n[True][1] == 2 and n[True][0] > n[False][0] + 0.3
