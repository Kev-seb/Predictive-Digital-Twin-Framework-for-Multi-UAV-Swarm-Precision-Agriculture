"""Improvement 5: uncertainty calibration metrics and the on-farm trial toolkit."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import trial
from src.evaluation import uncertainty as unc


def test_calibrated_forecasts_cover_at_their_level():
    rng = np.random.default_rng(0)
    mean = rng.normal(0, 1, 50_000)
    truth = mean + rng.normal(0, 0.5, mean.size)
    cov = unc.coverage(mean, np.full(mean.size, 0.5), truth)
    assert cov["90%"] == pytest.approx(0.90, abs=0.01) and cov["50%"] == pytest.approx(0.50, abs=0.01)
    over = unc.coverage(mean, np.full(mean.size, 0.25), truth)          # over-confident: too narrow
    assert over["90%"] < 0.7
    pit = unc.pit_histogram(mean, np.full(mean.size, 0.5), truth)
    assert max(pit) - min(pit) < 0.02                                   # flat when calibrated


def test_crps_rewards_accuracy_and_honest_spread():
    t = np.zeros(1000)
    assert unc.crps_gaussian(np.zeros(1000), np.full(1000, 1e-6), t) == pytest.approx(0, abs=1e-5)
    good = unc.crps_gaussian(np.full(1000, 0.1), np.full(1000, 0.1), t)
    bad = unc.crps_gaussian(np.full(1000, 0.5), np.full(1000, 0.1), t)
    assert good < bad
    # closed form at the mean: sd * (2 phi(0) - 1/sqrt(pi))
    assert unc.crps_gaussian([0.0], [1.0], [0.0]) == pytest.approx(2 * 0.3989423 - 1 / np.sqrt(np.pi), abs=1e-6)


def test_trial_design_randomises_within_blocks():
    d = trial.design(["A", "B", "C"], seed=1)
    assert len(d) == 6 and (d.groupby("block")["treatment"].nunique() == 2).all()
    assert trial.template_csv().startswith("block,plot,treatment,yield_t_ha")


def test_trial_analysis_finds_a_real_effect_and_not_a_null_one():
    real = trial.analyse(trial.simulate_trial(blocks=10, effect_t_ha=0.5, seed=2))
    y = real["outcomes"]["yield_t_ha"]
    assert y["significant"] and y["twin_better"] and y["ci95"][0] > 0 and y["p_permutation"] < 0.05
    f = real["outcomes"]["fungicide_l_ha"]
    assert f["difference"] < 0 and f["twin_better"]                     # less fungicide is better
    null = trial.analyse(trial.simulate_trial(blocks=10, effect_t_ha=0.0, seed=3))["outcomes"]["yield_t_ha"]
    assert not null["significant"] and null["ci95"][0] < 0 < null["ci95"][1]
    assert trial._blocks_needed(0.3, 0.3) < trial._blocks_needed(0.1, 0.3)


def test_trial_needs_two_blocks():
    df = trial.simulate_trial(blocks=1)
    assert "note" in trial.analyse(df)["outcomes"]["yield_t_ha"]
