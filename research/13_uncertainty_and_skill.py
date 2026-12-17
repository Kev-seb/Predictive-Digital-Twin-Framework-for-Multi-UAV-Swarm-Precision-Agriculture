"""
Validation of the twin's forecasts and of its uncertainty.

1. OSSE (simulated field with a hidden truth, 3 seeds, 30 days; drone RGB pass
   every 3 days, multispectral survey every 6): at every 3rd day the twin
   forecasts 1, 3, 7 and 14 days ahead under its forecast weather (the truth
   gets the real weather). Scored when that day arrives:
     - RMSE vs horizon, against persistence (tomorrow = today);
     - coverage of the 50/80/90/95 % intervals and CRPS.
2. Real flights (if outputs of scripts/replay_flights.py with samples.csv are
   given): coverage of the twin's predictive intervals for the next flight's
   NDVI (twin variance + observation variance).

Writes outputs/validation/uncertainty_skill.json, shown in the dashboard.

    python research/13_uncertainty_and_skill.py [replay_dir_with_replay_F1_and_replay_F2]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402

import digital_twin_api as api  # noqa: E402
from src.evaluation import uncertainty as unc  # noqa: E402

LAYERS = ("ndvi", "moisture", "fungus")
HORIZONS = (0, 1, 3, 7, 14)
DAYS = 30
OUT = ROOT / "outputs" / "validation" / "uncertainty_skill.json"


def osse(seed: int):
    c = TestClient(api.create_app())
    c.post("/sim/reset", json={"seed": seed, "simulated": True})
    ctx = c.app.state.ctx
    pending = defaultdict(list)       # target day -> [(h, layer, mean, sd, persistence)]
    scored = defaultdict(lambda: defaultdict(list))
    for day in range(1, DAYS + 1):
        c.post("/sim/advance", json={"days": 1})
        if day % 3 == 0:
            c.post("/sim/drone-pass", json={})
        if day % 6 == 0:
            c.post("/sim/survey", json={})
        twin, vf = ctx["twin"], ctx["virtual"]
        truth = {k: vf.truth.state.mean[k].astype(np.float64) for k in LAYERS}
        for h, layer, m, sd, pers in pending.pop(day, []):
            scored[(h, layer)]["mean"].append(m.ravel())
            scored[(h, layer)]["sd"].append(sd.ravel())
            scored[(h, layer)]["truth"].append(truth[layer].ravel())
            scored[(h, layer)]["persist"].append(pers.ravel())
        if day % 3 == 0 and day >= 6:
            for h in HORIZONS:
                if day + h > DAYS:
                    continue
                if h == 0:
                    f = twin
                else:
                    f = twin.fork()
                    w, _ = api.get_weather(*twin.state.grid.center_latlon(), h, source="synthetic",
                                           start_day=vf.sim_day + 1)
                    f.step(days=h, weather=w)
                for layer in LAYERS:
                    item = (h, layer, f.state.mean[layer].astype(np.float64).copy(),
                            np.sqrt(f.state.var[layer].astype(np.float64)),
                            twin.state.mean[layer].astype(np.float64).copy())
                    if h == 0:
                        scored[(0, layer)]["mean"].append(item[2].ravel())
                        scored[(0, layer)]["sd"].append(item[3].ravel())
                        scored[(0, layer)]["truth"].append(truth[layer].ravel())
                        scored[(0, layer)]["persist"].append(item[4].ravel())
                    else:
                        pending[day + h].append(item)
    return scored


def main():
    pooled = defaultdict(lambda: defaultdict(list))
    for seed in (1, 2, 3):
        for k, v in osse(seed).items():
            for name, arrs in v.items():
                pooled[k][name].extend(arrs)
    res = {"osse": {}, "setup": {"seeds": 3, "days": DAYS, "horizons": HORIZONS,
                                 "observations": "drone RGB every 3 days, multispectral every 6"}}
    for layer in LAYERS:
        rows = []
        for h in HORIZONS:
            v = pooled.get((h, layer))
            if not v:
                continue
            m, sd, t, p = (np.concatenate(v[n]) for n in ("mean", "sd", "truth", "persist"))
            s = unc.summary(m, sd, t)
            rows.append({"horizon_days": h, "rmse": round(s["rmse"], 4),
                         "persistence_rmse": round(float(np.sqrt(np.mean((p - t) ** 2))), 4),
                         "crps": round(s["crps"], 4), "coverage": {k: round(x, 3) for k, x in s["coverage"].items()},
                         "pit": s["pit"]})
        res["osse"][layer] = rows
        for r in rows:
            print(f"{layer:8s} h={r['horizon_days']:2d}  RMSE {r['rmse']:.4f}  persistence {r['persistence_rmse']:.4f}  "
                  f"CRPS {r['crps']:.4f}  coverage 90% {r['coverage']['90%']:.2f}  95% {r['coverage']['95%']:.2f}")
    if len(sys.argv) > 1:
        import pandas as pd
        frames = [pd.read_csv(p) for p in [*Path(sys.argv[1]).glob("replay_*/samples.csv"), *Path(sys.argv[1]).glob("*/samples.csv")]]
        if frames:
            df = pd.concat(frames)
            sd = np.sqrt(df["var"] + 0.0025)
            s = unc.summary(df["pred"], sd, df["observed"])
            res["real_flights"] = {"samples": s["n"], "rmse": round(s["rmse"], 4), "bias": round(s["bias"], 4),
                                   "crps": round(s["crps"], 4),
                                   "coverage": {k: round(x, 3) for k, x in s["coverage"].items()}, "pit": s["pit"]}
            print("real flights:", res["real_flights"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
