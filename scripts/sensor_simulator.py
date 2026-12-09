"""
Simulated field-water tubes for demos: reads the hidden "true" field of the
twin API's virtual field and posts water-depth readings, like low-cost IoT
water-level sensors (ultrasonic or pressure, over LoRa / GSM) would.

    python scripts/sensor_simulator.py --sensors 4 --every 5 --noise 0.5

A real sensor only needs two HTTP calls:
    POST /sensors/register  {"sensor_id": "tube-1", "kind": "water_depth_cm", "lat": .., "lon": ..}
    POST /sensors/reading   {"sensor_id": "tube-1", "value": -4.5}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request

API = f"http://{os.getenv('UAV_TWIN_API_HOST', '127.0.0.1')}:{os.getenv('UAV_TWIN_API_PORT', '8008')}"
FULL_DEPTH_CM, DRY_TABLE_CM = 6.0, -25.0       # same anchors as src/twin_core/ground_truth.py


def call(path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())


def depth_from_moisture(m: float) -> float:
    return (m - 0.6) / 0.4 * FULL_DEPTH_CM if m >= 0.6 else (1.0 - m / 0.6) * DRY_TABLE_CM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensors", type=int, default=4)
    ap.add_argument("--every", type=float, default=5.0, help="seconds between rounds")
    ap.add_argument("--noise", type=float, default=0.5, help="sensor noise sd, cm")
    ap.add_argument("--rounds", type=int, default=0, help="0 = run until stopped")
    a = ap.parse_args()
    zones = [z["zone_id"] for z in call("/twin/scouting-targets")["zone_risk"]]
    picks = random.Random(1).sample(zones, min(a.sensors, len(zones)))
    ids = []
    for z in picks:
        sid = f"tube-z{z}"
        r = call("/sensors/register", {"sensor_id": sid, "kind": "water_depth_cm", "zone_id": z})
        ids.append((sid, r["row"], r["col"]))
        print("registered", sid, "in zone", z)
    n = 0
    while not a.rounds or n < a.rounds:
        truth = call("/sim/truth/layers/moisture")
        for sid, r, c in ids:
            depth = depth_from_moisture(truth["values"][r][c]) + random.gauss(0, a.noise)
            res = call("/sensors/reading", {"sensor_id": sid, "value": round(depth, 1)})
            print(f"{sid}: {depth:5.1f} cm", "(assimilated)" if res.get("assimilated") else "")
        n += 1
        time.sleep(a.every)



if __name__ == "__main__":
    main()
