"""
On-farm trial: does twin-guided management beat farmer practice?

Design: randomised complete block design (RCBD). Each farm or field section is
a block; inside every block one plot is managed with the twin's advice and one
(or more) with the farmer's usual practice, assigned at random. Blocks absorb
differences in soil and water between farms; the comparison is within blocks.

Analysis per outcome (yield, input cost, net income, fungicide, water): the
within-block difference (twin - farmer), its mean, 95 % confidence interval
and paired t-test, plus a sign-flip permutation test (no normality needed) and
the number of blocks needed to detect the observed effect with 80 % power.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

TREATMENTS = ("twin", "farmer")
OUTCOMES = {"yield_t_ha": "Yield (t/ha)", "input_cost_rs_ha": "Input cost (Rs/ha)",
            "net_income_rs_ha": "Net income (Rs/ha)", "fungicide_l_ha": "Fungicide (L/ha)",
            "irrigation_mm": "Irrigation (mm)"}
HIGHER_IS_BETTER = {"yield_t_ha": True, "input_cost_rs_ha": False, "net_income_rs_ha": True,
                    "fungicide_l_ha": False, "irrigation_mm": False}


def design(blocks: Sequence[str], treatments: Sequence[str] = TREATMENTS, plots_per_treatment: int = 1,
           seed: int = 0) -> pd.DataFrame:
    """Plot list with the treatment randomised inside every block."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in blocks:
        trts = [t for t in treatments for _ in range(plots_per_treatment)]
        rng.shuffle(trts)
        for i, t in enumerate(trts, start=1):
            rows.append({"block": b, "plot": f"{b}-P{i}", "treatment": t, **{k: None for k in OUTCOMES},
                         "season": "", "note": ""})
    return pd.DataFrame(rows)


def template_csv(blocks: Sequence[str] = ("Farm1", "Farm2", "Farm3", "Farm4"), seed: int = 0) -> str:
    buf = io.StringIO()
    design(blocks, seed=seed).to_csv(buf, index=False)
    return buf.getvalue()


def analyse(df: pd.DataFrame, a: str = "twin", b: str = "farmer", permutations: int = 10_000,
            seed: int = 0) -> Dict[str, object]:
    out: Dict[str, object] = {"blocks": int(df["block"].nunique()), "outcomes": {}}
    for col, label in OUTCOMES.items():
        if col not in df or df[col].isna().all():
            continue
        means = df.dropna(subset=[col]).groupby(["block", "treatment"])[col].mean().unstack()
        if a not in means or b not in means:
            continue
        d = (means[a] - means[b]).dropna().to_numpy(dtype=np.float64)
        n = d.size
        if n < 2:
            out["outcomes"][col] = {"label": label, "blocks": n, "note": "need at least 2 blocks with both treatments"}
            continue
        mean, sd = float(d.mean()), float(d.std(ddof=1))
        se = sd / np.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        t_stat, p_t = stats.ttest_1samp(d, 0.0)
        p_perm = _sign_flip(d, permutations, seed)
        better = (mean > 0) == HIGHER_IS_BETTER[col]
        out["outcomes"][col] = {
            "label": label, "blocks": n, "twin_mean": round(float(means[a].mean()), 3),
            "farmer_mean": round(float(means[b].mean()), 3), "difference": round(mean, 3),
            "ci95": [round(mean - tcrit * se, 3), round(mean + tcrit * se, 3)],
            "p_paired_t": round(float(p_t), 4), "p_permutation": round(p_perm, 4),
            "significant": bool(p_t < 0.05), "twin_better": bool(better),
            "blocks_for_80pct_power": _blocks_needed(mean, sd)}
    return out


def _sign_flip(d: np.ndarray, permutations: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    if d.size <= 16:          # exact: every sign pattern
        signs = np.array(np.meshgrid(*[[-1, 1]] * d.size)).reshape(d.size, -1).T
    else:
        signs = rng.choice([-1, 1], size=(permutations, d.size))
    return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())


def _blocks_needed(mean: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> Optional[int]:
    if sd <= 0 or mean == 0:
        return None
    n = 2
    while n < 1000:
        ncp = abs(mean) / (sd / np.sqrt(n))
        tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
        if 1 - stats.nct.cdf(tcrit, n - 1, ncp) >= power:
            return n
        n += 1
    return None


def simulate_trial(blocks: int = 8, effect_t_ha: float = 0.3, block_sd: float = 0.6, plot_sd: float = 0.25,
                   seed: int = 0) -> pd.DataFrame:
    """Synthetic trial data, for testing the analysis and planning how many farms are needed."""
    rng = np.random.default_rng(seed)
    df = design([f"Farm{i + 1}" for i in range(blocks)], seed=seed)
    farm = {f"Farm{i + 1}": rng.normal(0, block_sd) for i in range(blocks)}
    y = [5.0 + farm[r.block] + (effect_t_ha if r.treatment == "twin" else 0.0) + rng.normal(0, plot_sd)
         for r in df.itertuples()]
    df["yield_t_ha"] = np.round(y, 3)
    df["fungicide_l_ha"] = [round(rng.normal(0.8 if t == "twin" else 2.0, 0.2), 2) for t in df["treatment"]]
    return df


def blocks_table(effect: float, sd: float) -> List[Dict[str, float]]:
    return [{"effect": e, "blocks": _blocks_needed(e, sd)} for e in (effect / 2, effect, effect * 2)]
