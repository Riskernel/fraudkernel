"""Tests for PSI/KS score drift, segment slice diagnostics, and paired champion-challenger comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel.eval import (
    compare_scores_paired,
    score_drift_ks,
    score_drift_psi,
    slice_disparity,
    slice_metrics,
)


def test_score_drift_psi_and_ks_detect_shift():
    rng = np.random.default_rng(12)
    ref = rng.beta(1.0, 10.0, 3_000)
    same = rng.beta(1.0, 10.0, 3_000)
    mod = rng.beta(1.5, 8.5, 3_000)
    big = rng.beta(4.0, 4.0, 3_000)

    p_same = score_drift_psi(ref, same)
    p_mod = score_drift_psi(ref, mod)
    p_big = score_drift_psi(ref, big)
    assert p_same["status"] == "stable" and p_same["psi"] < 0.05
    assert p_mod["psi"] > p_same["psi"]
    assert p_big["status"] == "significant" and p_big["psi"] >= 0.25
    assert len(p_big["bins"]) == 10

    # Constant scores never divide by zero.
    p_const = score_drift_psi(np.ones(50), np.ones(50))
    assert p_const["psi"] == 0.0 and p_const["status"] == "stable"

    ks_same = score_drift_ks(ref, same)
    ks_big = score_drift_ks(ref, big)
    assert ks_same["ks_stat"] < 0.06 and ks_same["p_value"] > 0.01
    assert ks_big["ks_stat"] > 0.5 and ks_big["p_value"] < 1e-6
    assert score_drift_ks([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])["p_value"] == 1.0


def test_drift_validation_errors():
    with pytest.raises(ValueError, match="n_bins"):
        score_drift_psi([0.1, 0.2], [0.1, 0.2], n_bins=1)
    with pytest.raises(ValueError, match="eps"):
        score_drift_psi([0.1, 0.2], [0.1, 0.2], eps=0.0)
    with pytest.raises(ValueError, match="non-empty"):
        score_drift_ks([], [0.1])
    with pytest.raises(ValueError, match="finite"):
        score_drift_ks([0.1, float("nan")], [0.1, 0.2])


def test_slice_metrics_uses_global_threshold_and_computes_disparity():
    rng = np.random.default_rng(5)
    n = 2_000
    slices = np.array(["card"] * 1_000 + ["wire"] * 990 + ["tiny"] * 10, dtype=object)
    slices[0] = np.nan
    y = (rng.random(n) < 0.05).astype(int)
    # Wire scores sit higher on average, creating higher alert rate & FPR under a single global cutoff.
    score = np.where(slices == "wire", 0.35, 0.05) + 0.55 * y + rng.uniform(0.0, 0.15, n)
    amt = rng.uniform(10.0, 500.0, n)

    tab = slice_metrics(y, score, slices, amount=amt, budget=0.05, min_rows=20)
    assert set(tab["slice"]) == {"card", "wire"}  # tiny (10) and missing (1) skipped
    by = tab.set_index("slice")
    assert by.loc["wire", "alert_rate"] > by.loc["card", "alert_rate"]
    assert by.loc["wire", "recall"] > by.loc["card", "recall"]
    assert "dollar_recall" in tab.columns

    disp = slice_disparity(tab)
    assert disp["n_slices"] == 2
    assert disp["recall_gap"] is not None and disp["recall_gap"] > 0.0
    assert slice_disparity(pd.DataFrame())["n_slices"] == 0


def test_slice_metrics_validation():
    with pytest.raises(ValueError, match="budget"):
        slice_metrics([0, 1], [0.1, 0.9], ["a", "a"], budget=0.0)
    with pytest.raises(ValueError, match="min_rows"):
        slice_metrics([0, 1], [0.1, 0.9], ["a", "a"], min_rows=0)
    with pytest.raises(ValueError, match="same length"):
        slice_metrics([0, 1], [0.1, 0.9], ["a"])
    with pytest.raises(ValueError, match="same length"):
        slice_metrics([0, 1], [0.1, 0.9], ["a", "a"], amount=[10.0])


def test_compare_scores_paired_detects_stronger_challenger():
    rng = np.random.default_rng(21)
    n = 3_000
    y = (rng.random(n) < 0.04).astype(int)
    champ = 0.25 * y + rng.random(n)
    chall = 0.80 * y + rng.random(n) * 0.4
    amt = rng.uniform(20.0, 1000.0, n)
    days = np.repeat(np.arange(30), n // 30)

    res = compare_scores_paired(y, champ, chall, amount=amt, budget=0.05, n_boot=80, seed=4, cluster=days)
    res2 = compare_scores_paired(y, champ, chall, amount=amt, budget=0.05, n_boot=80, seed=4, cluster=days)
    assert res == res2  # deterministic
    for key in ("recall_at_budget", "dollar_recall", "pr_auc", "auc"):
        m = res["metrics"][key]
        assert m["challenger"] > m["champion"]
        assert m["delta"] > 0.0 and m["significant"] is True

    # Identical scores give zero delta and non-significant.
    tie = compare_scores_paired(y, champ, champ, budget=0.05, n_boot=30, seed=1)
    assert tie["metrics"]["auc"]["delta"] == 0.0
    assert tie["metrics"]["auc"]["significant"] is False

    with pytest.raises(ValueError, match="budget"):
        compare_scores_paired(y, champ, chall, budget=2.0)
    with pytest.raises(ValueError, match="same length"):
        compare_scores_paired(y, champ[:-1], chall)
    with pytest.raises(ValueError, match="same length"):
        compare_scores_paired(y, champ, chall, cluster=days[:-1])
    with pytest.raises(ValueError, match="same length"):
        compare_scores_paired(y, champ, chall, amount=amt[:-1])
