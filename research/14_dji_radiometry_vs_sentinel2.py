"""
14 - Is the drone NDVI right? Raw DN vs DJI sunlight-sensor calibration, checked against Sentinel-2.

Sentinel-2 L2A is an independent, atmospherically corrected reference. For every field-stage flight
the nearest clear scene within +/- WINDOW days is read over the same field grid; the field-median NDVI
of the drone (raw DNs, and calibrated with src/core/dji_radiometry.py) is compared with it.

Inputs:  outputs/replay_raw_dn/<F>/report.json  (replay with --radiometry raw)
         outputs/replay/<F>/report.json         (replay with --radiometry dji)
Output:  outputs/validation/dji_vs_sentinel2.json

Caveats: 10 m satellite pixels include bunds and field edges; a few days between the flight and the
scene; one field median per flight, so the statistics rest on ~16 pairs.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.twin_core import FieldGrid  # noqa: E402
from src.twin_core import sentinel2 as s2  # noqa: E402

WINDOW = 6
MIN_CLEAR = 0.5
OUT = ROOT / "outputs" / "validation" / "dji_vs_sentinel2.json"
CACHE = ROOT / "outputs" / "validation" / "s2_field_ndvi_cache.json"


def field_s2(grid, date: dt.date, cache: dict, key: str):
    ck = f"{key}|{date.isoformat()}"
    if ck in cache:
        return cache[ck]
    best = None
    try:
        items = s2.search(s2.field_bbox(grid), date - dt.timedelta(days=WINDOW), date + dt.timedelta(days=WINDOW),
                          max_cloud=80.0, limit=20)
    except Exception as e:
        print(f"  search failed {date}: {e}")
        return None
    items.sort(key=lambda it: abs((dt.date.fromisoformat(it["datetime"][:10]) - date).days))
    for it in items[:6]:
        try:
            sc = s2.scene_ndvi(it, grid)
        except Exception as e:
            print(f"  read failed {it['id']}: {e}")
            continue
        if sc["clear_fraction"] >= MIN_CLEAR:
            nd = sc["ndvi"]
            best = {"scene": it["id"], "date": sc["date"], "clear": round(sc["clear_fraction"], 3),
                    "ndvi_median": round(float(np.nanmedian(nd)), 4),
                    "ndvi_p90": round(float(np.nanpercentile(nd, 90)), 4),
                    "gap_days": (dt.date.fromisoformat(sc["date"]) - date).days}
            break
    cache[ck] = best
    CACHE.write_text(json.dumps(cache, indent=1))
    return best


def stats(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    return {"n": int(len(x)), "bias": round(float(d.mean()), 4), "rmse": round(float(np.sqrt((d ** 2).mean())), 4),
            "mae": round(float(np.abs(d).mean()), 4),
            "r": round(float(np.corrcoef(x, y)[0, 1]), 3) if len(x) > 2 and np.std(x) > 0 else None,
            "drone_range": round(float(x.max() - x.min()), 3), "s2_range": round(float(y.max() - y.min()), 3)}


def main():
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    pairs = []
    for field in ("F1", "F2"):
        raw = json.loads((ROOT / "outputs" / "replay_raw_dn" / field / "report.json").read_text())
        dji = json.loads((ROOT / "outputs" / "replay" / field / "report.json").read_text())
        grid = FieldGrid(**{k: raw["grid"][k] for k in ("origin_lat", "origin_lon", "rows", "cols", "cell_size_m")})
        dji_by = {r["flight_id"]: r for r in dji["flights"]}
        for r in raw["flights"]:
            if "observed_ndvi" not in r or "observed_ndvi" not in dji_by.get(r["flight_id"], {}):
                continue
            date = dt.date.fromisoformat(r["date"])
            ref = field_s2(grid, date, cache, field)
            row = {"field": field, "flight": r["flight_id"], "date": r["date"], "stage": r["stage_labelled"],
                   "drone_raw": r["observed_ndvi"], "drone_dji": dji_by[r["flight_id"]]["observed_ndvi"],
                   "s2": ref}
            pairs.append(row)
            print(f"{field} {r['flight_id']} {r['date']} {r['stage_labelled']:10s} raw {row['drone_raw']:.3f} "
                  f"dji {row['drone_dji']:.3f}  S2 " + (f"{ref['ndvi_median']:.3f} ({ref['gap_days']:+d} d, "
                                                       f"{ref['clear']:.0%} clear)" if ref else "no clear scene"))
    ok = [p for p in pairs if p["s2"]]
    res = {"window_days": WINDOW, "min_clear": MIN_CLEAR, "pairs": pairs,
           "raw_vs_s2": stats([p["drone_raw"] for p in ok], [p["s2"]["ndvi_median"] for p in ok]) if ok else None,
           "dji_vs_s2": stats([p["drone_dji"] for p in ok], [p["s2"]["ndvi_median"] for p in ok]) if ok else None}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print("\nraw vs S2:", res["raw_vs_s2"])
    print("dji vs S2:", res["dji_vs_s2"])
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
