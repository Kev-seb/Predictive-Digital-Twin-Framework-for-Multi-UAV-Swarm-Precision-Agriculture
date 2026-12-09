"""
Hybrid physics + ML: can a learned model correct the twin's NDVI forecast errors?

Data: per-cell samples from the real-flight replay (scripts/replay_flights.py writes
outputs/replay/<field>/samples.csv): the twin's forecast of the next flight (after it
assimilated earlier flights), its variance, the days since the last flight, thermal
time, the weather in between, and the NDVI that was then observed.

Target: observed - forecast. Models: ridge regression and gradient boosting, on
features that are known at forecast time. Evaluation, from honest to optimistic:

  * leave-one-field-out: train on F1, test on F2 and the reverse (a new farm);
  * leave-one-flight-out within the pooled data (a new date on a known farm).

Cells of one flight are strongly correlated, so a random split would leak; it
is not used. Two baselines guard against learning the wrong thing:
  * constant bias: the training mean error added to every forecast;
  * climatology: ignore the twin, predict the training mean observed NDVI.
If climatology is about as good as the hybrid, the observations carry no
crop signal (e.g. uncalibrated imagery that reads the same all season) and a
"correction" would only teach the twin the sensor's flaw. The correction is
adopted only if it beats the twin by > 2 % AND climatology by > 10 % in the
leave-one-field-out test. The card in models/hybrid/ records the result either way.

    python scripts/replay_flights.py --field F1 --no-maps   (and F2)
    python research/12_hybrid_residual.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["pred", "var", "gap_days", "gdd", "temp_mean", "rain_sum"]
OUT = ROOT / "models" / "hybrid"


def load(dirs):
    frames = []
    for field, d in dirs.items():
        p = Path(d) / "samples.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["field"] = field
            frames.append(df)
    if not frames:
        sys.exit("No samples.csv found: run scripts/replay_flights.py for F1 and F2 first.")
    df = pd.concat(frames, ignore_index=True)
    df["resid"] = df["observed"] - df["pred"]
    return df


def models():
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "boosting": HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,
                                                      l2_regularization=1.0)}


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))


def baselines(df, group_col):
    e_bias, e_clim = [], []
    for g in sorted(df[group_col].unique()):
        tr, te = df[df[group_col] != g], df[df[group_col] == g]
        e_bias.append((te["observed"] - (te["pred"] + tr["resid"].mean())).values)
        e_clim.append((te["observed"] - tr["observed"].mean()).values)
    return {"constant_bias_rmse": round(rmse(np.concatenate(e_bias)), 4),
            "climatology_rmse": round(rmse(np.concatenate(e_clim)), 4)}


def evaluate(df, group_col):
    out = {"baselines": baselines(df, group_col)}
    for name, _ in models().items():
        errs_base, errs_hyb = [], []
        per_group = {}
        for g in sorted(df[group_col].unique()):
            tr, te = df[df[group_col] != g], df[df[group_col] == g]
            if tr.empty or te.empty:
                continue
            m = models()[name].fit(tr[FEATURES], tr["resid"])
            corrected = te["pred"] + m.predict(te[FEATURES])
            e0, e1 = te["observed"] - te["pred"], te["observed"] - corrected
            errs_base.append(e0.values)
            errs_hyb.append(e1.values)
            per_group[str(g)] = {"twin": round(rmse(e0), 4), "hybrid": round(rmse(e1), 4), "n": int(len(te))}
        b, h = rmse(np.concatenate(errs_base)), rmse(np.concatenate(errs_hyb))
        out[name] = {"twin_rmse": round(b, 4), "hybrid_rmse": round(h, 4),
                     "change_pct": round((h / b - 1) * 100, 1), "per_group": per_group}
    return out


def main():
    dirs = {f: (Path(sys.argv[1]) / f"replay_{f}" if len(sys.argv) > 1 else ROOT / "outputs" / "replay" / f)
            for f in ("F1", "F2")}
    df = load(dirs)
    print(f"{len(df)} cell samples from {df['flight'].nunique()} flights on {df['field'].nunique()} field(s)")
    res = {"samples": int(len(df)), "flights": int(df["flight"].nunique()), "features": FEATURES}
    if df["field"].nunique() > 1:
        res["leave_one_field_out"] = evaluate(df, "field")
    res["leave_one_flight_out"] = evaluate(df, "flight")
    for k in ("leave_one_field_out", "leave_one_flight_out"):
        if k in res:
            b = res[k]["baselines"]
            print(f"{k:22s} baselines: constant bias {b['constant_bias_rmse']:.4f}  climatology {b['climatology_rmse']:.4f}")
        for name, r in res.get(k, {}).items():
            if name == "baselines":
                continue
            print(f"{k:22s} {name:9s} twin RMSE {r['twin_rmse']:.4f}  hybrid {r['hybrid_rmse']:.4f}  ({r['change_pct']:+.1f}%)")
    key = "leave_one_field_out" if "leave_one_field_out" in res else "leave_one_flight_out"
    best = min(((k, v) for k, v in res[key].items() if k != "baselines"), key=lambda kv: kv[1]["hybrid_rmse"])
    clim = res[key]["baselines"]["climatology_rmse"]
    beats_twin = best[1]["change_pct"] < -2.0
    beats_clim = best[1]["hybrid_rmse"] < 0.9 * clim
    adopt = beats_twin and beats_clim
    if adopt:
        reason = "lowers forecast RMSE on unseen data and beats climatology"
    elif beats_twin:
        reason = (f"beats the twin ({best[1]['hybrid_rmse']:.3f} vs {best[1]['twin_rmse']:.3f}) but not a "
                  f"no-physics climatology ({clim:.3f}): the observations carry no crop signal to learn from "
                  f"(uncalibrated imagery?), so the correction would only learn the sensor's flaw")
    else:
        reason = "does not lower forecast RMSE on unseen data by more than 2%"
    res["decision"] = {"test": key, "best_model": best[0], "adopted": adopt, "reason": reason + "; the twin stays physics-only" if not adopt else reason}
    OUT.mkdir(parents=True, exist_ok=True)
    stale = OUT / "ndvi_residual.pkl"
    if stale.exists() and not adopt:
        stale.unlink()
    if adopt:
        m = models()[best[0]].fit(df[FEATURES], df["resid"])
        with open(OUT / "ndvi_residual.pkl", "wb") as fh:
            pickle.dump({"model": m, "features": FEATURES}, fh)
    (OUT / "ndvi_residual_card.json").write_text(json.dumps(res, indent=2))
    print("decision:", res["decision"])


if __name__ == "__main__":
    main()
