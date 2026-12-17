"""
OSSE for the spatial spreading of partial observations (assimilation.spread_to_unobserved).

A hidden virtual field evolves; every 3 days a noisy NDVI and moisture image covers
only the west half (the rest is "cloud"). Error is measured on the unobserved east
half, with and without spreading. Three seeds, 21 days.

    python research/11_validate_spatial_spread.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

import digital_twin_api as api  # noqa: E402
from src.twin_core import assimilation as da  # noqa: E402

NOISE_SD = {"ndvi": 0.03, "moisture": 0.08}


def run(seed: int, spread: bool):
    da.RHO_MIN = 0.05 if spread else 2.0           # 2.0 disables spreading
    da.CORR_LENGTH_M.update({"ndvi": 10.0, "moisture": 10.0})   # test both layers
    c = TestClient(api.create_app())
    c.post("/sim/reset", json={"seed": seed, "simulated": True})
    rng = np.random.default_rng(seed)
    twin = api_twin(c)
    errs = {k: [] for k in NOISE_SD}
    for day in range(21):
        c.post("/sim/advance", json={"days": 1})
        truth = {k: np.array(c.get(f"/sim/truth/layers/{k}").json()["values"]) for k in NOISE_SD}
        east = np.zeros(truth["ndvi"].shape, bool)
        east[:, truth["ndvi"].shape[1] // 2:] = True
        if day % 3 == 0:
            for k, sd in NOISE_SD.items():
                obs = truth[k] + rng.normal(0, sd, truth[k].shape)
                obs[east] = np.nan
                twin.observe_grid(k, obs, source="multispectral", obs_var=sd ** 2)
        for k in NOISE_SD:
            errs[k].append(float(np.sqrt(np.mean((twin.state.mean[k][east] - truth[k][east]) ** 2))))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def api_twin(c):
    return c.app.state.ctx["twin"]


if __name__ == "__main__":
    res = {s: [run(seed, s) for seed in (1, 2, 3)] for s in (False, True)}
    for k in NOISE_SD:
        off = np.mean([r[k] for r in res[False]])
        on = np.mean([r[k] for r in res[True]])
        print(f"{k:9s} RMSE on unobserved half: without {off:.4f}  with spreading {on:.4f}  "
              f"({(1 - on / off) * 100:+.1f}% better)")
