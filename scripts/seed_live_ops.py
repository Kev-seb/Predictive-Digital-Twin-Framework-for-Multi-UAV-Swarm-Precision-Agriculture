"""
Fill the Live operations pages with simulated data (no hardware): neighbour fields with disease reports,
field measurements, two simulated sensors with a day of readings, a simulated crop-height model, example
leaf checks and a simulated phone scouting mission. Everything is saved, so it is there after a refresh.

    python scripts/seed_live_ops.py            # the twin API must be running (port 8008)
"""
from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
API = "http://127.0.0.1:8008"
RNG = np.random.default_rng(7)
LEAVES = ROOT / "data/external/rice_disease/sethy_2020/images/Rice Leaf Disease Images"


def call(method: str, path: str, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def field_points():
    g = call("GET", "/twin/state")["grid"]
    lat0, lon0, cell, rows, cols = g["origin_lat"], g["origin_lon"], g["cell_size_m"], g["rows"], g["cols"]

    def at(fr, fc):        # fraction of the field from the north-west corner -> lat, lon
        return (lat0 - fr * rows * cell / 110_540.0,
                lon0 + fc * cols * cell / (111_320.0 * math.cos(math.radians(lat0))))
    return at, rows * cell, cols * cell


def seed_region(at):
    lat, lon = at(0.5, 0.5)
    have = {f["name"] for f in call("GET", "/region?days=3")["fields"]}
    dlat, dlon = 1 / 110_540.0, 1 / (111_320.0 * math.cos(math.radians(lat)))
    # The forecast wind blows from the north-east here, so the infected field sits up there.
    neigh = [("Murugan's field", 300, 280, 1.2, "blast", 0.18), ("Lakshmi's field", -420, 150, 0.8, "blast", 0.02),
             ("Temple land", 150, -380, 2.0, "brown_spot", 0.06), ("Selvi's field", -250, -300, 1.0, "sheath_blight", None)]
    for name, n_m, e_m, area, dis, sev in neigh:
        if name in have:
            continue
        call("POST", "/region/fields", {"name": name, "lat": lat + n_m * dlat, "lon": lon + e_m * dlon,
                                        "area_ha": area, "disease": dis, "severity": sev})
    print("region: neighbour fields ready")


def seed_measurements(at):
    if call("GET", "/twin/ground-truth")["rows"]:
        print("measurements: already present")
        return
    rows, d = [], time.strftime("%Y-%m-%d")
    pts = [(0.2, 0.2), (0.2, 0.8), (0.5, 0.5), (0.8, 0.3), (0.8, 0.8), (0.35, 0.55)]
    for i, (fr, fc) in enumerate(pts):
        lat, lon = at(fr, fc)
        rows.append({"kind": "spad", "value": round(float(RNG.normal(38, 3)), 1), "lat": lat, "lon": lon,
                     "date": d, "note": f"simulated SPAD, point {i + 1}"})
    for fr, fc, ses in [(0.3, 0.5, 5), (0.7, 0.2, 1)]:
        lat, lon = at(fr, fc)
        rows.append({"kind": "disease_ses", "value": ses, "lat": lat, "lon": lon, "date": d,
                     "note": "simulated scouting score"})
    for fr, fc, v in [(0.5, 0.2, 5.0), (0.5, 0.8, 2.5)]:
        lat, lon = at(fr, fc)
        rows.append({"kind": "water_depth_cm", "value": v, "lat": lat, "lon": lon, "date": d, "note": "simulated water tube"})
    lat, lon = at(0.6, 0.6)
    rows.append({"kind": "leaf_n_pct", "value": 2.6, "lat": lat, "lon": lon, "date": d, "note": "simulated lab result"})
    for fr, fc, y in [(0.25, 0.25, 5.1), (0.5, 0.5, 4.6), (0.75, 0.75, 5.4)]:
        lat, lon = at(fr, fc)
        rows.append({"kind": "yield_t_ha", "value": y, "lat": lat, "lon": lon, "date": d, "note": "simulated crop cut"})
    out = call("POST", "/twin/ground-truth", {"rows": rows})
    print(f"measurements: {len(out['assimilated'])} assimilated, {len(out['skipped'])} skipped")


def seed_sensors(at):
    have = {s["sensor_id"] for s in call("GET", "/sensors")["sensors"]}
    now = time.time()
    for sid, kind, (fr, fc), base, amp in [("water-tube-1", "water_depth_cm", (0.3, 0.3), 4.0, 1.5),
                                           ("soil-probe-1", "soil_vwc_pct", (0.7, 0.7), 42.0, 4.0)]:
        if sid in have:
            continue
        lat, lon = at(fr, fc)
        call("POST", "/sensors/register", {"sensor_id": sid, "kind": kind, "lat": lat, "lon": lon})
        for k in range(48):                                    # one day, every 30 min
            ts = now - (47 - k) * 1800
            v = base + amp * math.sin(k / 48 * 2 * math.pi) - 0.04 * k + float(RNG.normal(0, 0.2))
            call("POST", "/sensors/reading", {"sensor_id": sid, "value": round(v, 2), "timestamp": ts})
    print("sensors: 2 simulated sensors with 24 h of readings")


def seed_canopy(height_m, width_m):
    if call("GET", "/twin/canopy-height").get("available"):
        print("crop height: already present")
        return
    import rasterio
    from rasterio.transform import from_origin
    n = 200
    yy, xx = np.mgrid[0:n, 0:n] / n
    crop = 0.75 + 0.08 * np.sin(xx * 9) * np.cos(yy * 7) + RNG.normal(0, 0.02, (n, n))
    crop[(xx - 0.65) ** 2 + (yy - 0.35) ** 2 < 0.008] = 0.25         # a lodged patch
    ground = 12.0 + 0.3 * xx
    dsm = (ground + crop).astype("float32")
    dsm[:, :4] = ground[:, :4]; dsm[:4, :] = ground[:4, :]             # bunds: bare ground at the edges
    path = Path(tempfile.gettempdir()) / "simulated_dsm.tif"
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs="EPSG:32644", transform=from_origin(500000, 1200000, width_m / n, height_m / n)) as d:
        d.write(dsm, 1)
    import requests
    r = requests.post(API + "/twin/canopy-height", files={"dsm": ("simulated_dsm.tif", path.read_bytes(), "image/tiff")},
                      timeout=120)
    print("crop height:", "ok" if r.ok else r.text[:200])


def seed_leaf_checks():
    from PIL import Image
    from src.ai_engine import leaf_disease as ld
    from src.dashboard import leaf_check as lc
    if len(lc.load_history()) >= 4 or not ld.available():
        print("leaf checks: already present" if ld.available() else "leaf checks: model missing")
        return
    for cls in ["Brownspot", "Bacterialblight", "Tungro", "Blast"]:
        files = sorted((LEAVES / cls).glob("*.jpg"))[3:5]
        for f in files:
            data = f.read_bytes()
            res = ld.predict(Image.open(io.BytesIO(data)), top=7)
            lc.save_check(data, f.name, res, ld.fungal_probability(res))
    print(f"leaf checks: {len(lc.load_history())} saved")


def seed_mission(at):
    """A simulated phone scouting walk through the field, recorded like a real Live Field mission."""
    from src.mission import mission_database as db
    if any(m.get("status") == "completed" and (m.get("total_frames") or 0) > 0 and "Simulated" in (m.get("name") or "")
           for m in db.list_missions(50)):
        print("scouting mission: already present")
        return
    from src.live_mode.live_field_controller import LiveFieldController
    c = LiveFieldController()
    lat0, lon0 = at(0.5, 0.5)
    c.start_mission(name="Simulated scouting walk", field_lat=lat0, field_lon=lon0, field_name="Sample paddy")
    imgs = [p for cls in ["Blast", "Brownspot", "Bacterialblight", "Tungro"] for p in sorted((LEAVES / cls).glob("*.jpg"))[:4]]
    for i, p in enumerate(imgs):
        fr, fc = 0.15 + 0.7 * (i // 4) / 3, 0.15 + 0.7 * ((i % 4) if (i // 4) % 2 == 0 else 3 - i % 4) / 3
        lat, lon = at(fr, fc)
        c.ingest_telemetry({"lat": lat, "lon": lon, "alt": 1.5, "heading": 90.0, "speed": 1.0, "accuracy": 3.0,
                            "timestamp": time.time()})
        c.ingest_jpeg_frame(p.read_bytes())
        time.sleep(0.6)
    time.sleep(3)
    c.stop_mission()
    time.sleep(1)
    print(f"scouting mission: {len(imgs)} frames recorded")


def main():
    at, h_m, w_m = field_points()
    seed_region(at)
    seed_measurements(at)
    seed_sensors(at)
    seed_canopy(h_m, w_m)
    seed_leaf_checks()
    seed_mission(at)
    print("done: refresh the Live operations pages")


if __name__ == "__main__":
    main()
