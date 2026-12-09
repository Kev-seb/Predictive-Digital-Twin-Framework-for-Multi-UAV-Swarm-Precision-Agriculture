"""
Is the twin's uncertainty honest?

* coverage: the share of true values inside the twin's central p-intervals
  (mean +- z_p * sd). Calibrated: 90 % intervals hold the truth 90 % of the
  time. Lower = over-confident, higher = too cautious.
* CRPS (continuous ranked probability score) of a Gaussian forecast, closed
  form (Gneiting & Raftery 2007). Lower is better; for a perfect point forecast
  it equals the absolute error, so it rewards both accuracy and sharpness.
* PIT histogram: where the truth falls in the forecast distribution; flat
  when calibrated, U-shaped when over-confident.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.stats import norm

LEVELS = (0.5, 0.8, 0.9, 0.95)


def coverage(mean, sd, truth, levels: Sequence[float] = LEVELS) -> Dict[str, float]:
    mean, sd, truth = (np.asarray(a, dtype=np.float64).ravel() for a in (mean, sd, truth))
    ok = np.isfinite(mean) & np.isfinite(sd) & np.isfinite(truth) & (sd > 0)
    z = np.abs(truth[ok] - mean[ok]) / sd[ok]
    return {f"{int(p * 100)}%": float((z <= norm.ppf(0.5 + p / 2)).mean()) for p in levels}


def crps_gaussian(mean, sd, truth) -> float:
    mean, sd, truth = (np.asarray(a, dtype=np.float64).ravel() for a in (mean, sd, truth))
    ok = np.isfinite(mean) & np.isfinite(sd) & np.isfinite(truth) & (sd > 0)
    z = (truth[ok] - mean[ok]) / sd[ok]
    crps = sd[ok] * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(crps.mean())


def pit_histogram(mean, sd, truth, bins: int = 10) -> list:
    mean, sd, truth = (np.asarray(a, dtype=np.float64).ravel() for a in (mean, sd, truth))
    ok = np.isfinite(mean) & np.isfinite(sd) & np.isfinite(truth) & (sd > 0)
    pit = norm.cdf((truth[ok] - mean[ok]) / sd[ok])
    h, _ = np.histogram(pit, bins=bins, range=(0, 1))
    return (h / max(h.sum(), 1)).round(4).tolist()


def summary(mean, sd, truth) -> Dict[str, object]:
    err = np.asarray(truth, dtype=np.float64).ravel() - np.asarray(mean, dtype=np.float64).ravel()
    err = err[np.isfinite(err)]
    return {"n": int(err.size), "rmse": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
            "bias": float(np.mean(err)) if err.size else None,
            "coverage": coverage(mean, sd, truth), "crps": crps_gaussian(mean, sd, truth),
            "pit": pit_histogram(mean, sd, truth)}
