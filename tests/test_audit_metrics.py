"""New fraudkernel.eval pieces: PR-AUC, calibration, bootstrap, daily queue, label maturity, threshold, windows."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fraudkernel import eval as E
from fraudkernel.baselines import GradientBoosting
from fraudkernel.eval import metrics as M
from fraudkernel.features import build_features
from fraudkernel.sim import CostModel, make

DAY = 86_400.0


# --- PR-AUC and calibration -------------------------------------------------------------------------
def test_pr_auc_perfect_and_no_skill():
    y = np.array([0, 0, 0, 1, 1])
    assert M.pr_auc(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.05).astype(int)
    assert M.pr_auc(y, rng.random(20_000)) == pytest.approx(0.05, abs=0.02)  # no-skill baseline = fraud rate


def test_pr_auc_edge_cases():
    assert math.isnan(M.pr_auc([0, 0, 0], [0.1, 0.2, 0.3]))
    assert math.isnan(M.pr_auc([1, 1], [0.1, 0.2]))
    with pytest.raises(ValueError, match="empty"):
        M.pr_auc([], [])


def test_calibration_table_hand_example():
    p = np.array([0.1] * 10 + [0.9] * 10)
    y = np.array([0] * 9 + [1] + [1] * 9 + [0])
    t = M.calibration_table(y, p, n_bins=2)
    assert t["n"].tolist() == [10, 10]
    assert t["fraud_rate"].tolist() == pytest.approx([0.1, 0.9])
    assert M.expected_calibration_error(y, p, 2) == pytest.approx(0.0)
    assert M.brier_score(y, p) == pytest.approx(0.09)


def test_calibration_rejects_non_probabilities_and_bad_input():
    with pytest.raises(ValueError, match="probabilities"):
        M.calibration_table([0, 1], [0.2, 1.5])
    with pytest.raises(ValueError, match="NaN"):
        M.calibration_table([0, 1], [0.2, np.nan])
    with pytest.raises(ValueError, match="empty"):
        M.calibration_table([], [])
    with pytest.raises(ValueError, match="same length"):
        M.brier_score([0, 1], [0.1])


# --- bootstrap ----------------------------------------------------------------------------------------
def test_bootstrap_ci_is_seeded_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(2_000) < 0.1).astype(int)
    s = y * 0.5 + rng.random(2_000)
    a = E.bootstrap_ci(M.auc, y, s, n_boot=100, seed=3)
    b = E.bootstrap_ci(M.auc, y, s, n_boot=100, seed=3)
    assert a == b
    assert a["lo"] <= a["estimate"] <= a["hi"]
    assert a["n_valid"] == 100


def test_bootstrap_ci_failure_cases():
    with pytest.raises(ValueError):
        E.bootstrap_ci(M.auc)
    with pytest.raises(ValueError):
        E.bootstrap_ci(M.auc, np.array([]), np.array([]))
    with pytest.raises(ValueError):
        E.bootstrap_ci(M.auc, np.array([0, 1]), np.array([0.1]))
    with pytest.raises(ValueError):
        E.bootstrap_ci(M.auc, np.array([0, 1]), np.array([0.1, 0.2]), alpha=1.5)
    one_class = E.bootstrap_ci(M.auc, np.zeros(10), np.arange(10.0), n_boot=5)
    assert one_class["n_valid"] == 0 and math.isnan(one_class["lo"])


# --- daily queue --------------------------------------------------------------------------------------
def test_daily_queue_hand_example():
    t = np.array([0, 1, 2, 3, DAY, DAY + 1, DAY + 2])  # day 0: four events, day 1: three
    y = np.array([0, 1, 0, 0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.5, 0.2, 0.3, 0.9, 0.8])
    q = E.daily_queue(t, y, s, per_day=1)
    assert q["alerts"].tolist() == [1, 1]
    assert q["caught"].tolist() == [1, 0]  # day 1 top score is the legit event
    assert E.daily_queue_recall(t, y, s, per_day=1) == pytest.approx(1 / 3)
    assert E.daily_queue_recall(t, y, s, per_day=2) == pytest.approx(2 / 3)


def test_daily_queue_failure_cases():
    with pytest.raises(ValueError):
        E.daily_queue([0, 1], [0, 1], [0.1, 0.2], per_day=0)
    with pytest.raises(ValueError):
        E.daily_queue([0, 1], [0, 1], [0.1], per_day=1)
    assert math.isnan(E.daily_queue_recall([0, 1], [0, 0], [0.1, 0.2], per_day=1))


# --- label maturity -----------------------------------------------------------------------------------
def test_label_maturity_curve_counts_never_arriving_labels():
    t = np.zeros(5)
    y = np.array([1, 1, 1, 1, 0])
    lt = np.array([1 * DAY, 5 * DAY, 20 * DAY, np.nan, 2 * DAY])
    c = E.label_maturity_curve(t, lt, y, grid_days=(1, 7, 30))
    assert c["share_labeled"].tolist() == pytest.approx([0.25, 0.5, 0.75])  # plateau below 1: one label never comes
    assert math.isnan(E.label_maturity_curve(t, lt, np.zeros(5), grid_days=(1,))["share_labeled"][0])


def test_recall_with_matured_labels_changes_only_the_answer_key():
    t = np.zeros(4)
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.1, 0.5, 0.2])
    lt = np.array([2 * DAY, 40 * DAY, np.nan, np.nan])
    r = E.recall_with_matured_labels(t, lt, y, s, budget=0.25, grid_days=(1, 7, 60))
    assert math.isnan(r["recall"][0]) and r["fraud_seen"][0] == 0
    assert r["recall"][1] == 1.0 and r["fraud_seen"][1] == 1
    assert r["recall"][2] == 0.5 and r["fraud_seen"][2] == 2


# --- cost-optimal threshold ---------------------------------------------------------------------------
def test_cost_optimal_threshold_hand_example():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    amt = np.array([100.0, 50.0, 10.0, 10.0, 10.0])
    cm = CostModel(review_cost_usd=5.0, friction_cost_usd=3.0)
    c = E.cost_optimal_threshold(y, s, amt, cm)
    assert (c.alerts, c.threshold) == (2, 0.8)
    assert c.net_benefit == pytest.approx(150 - 10)
    assert c.loss_prevented == pytest.approx(150) and c.friction_cost == 0
    assert c.alert_share == pytest.approx(0.4)


def test_cost_optimal_threshold_no_profitable_alert_and_ties():
    cm = CostModel(review_cost_usd=100.0, friction_cost_usd=0.0)
    c = E.cost_optimal_threshold([1, 0], [0.9, 0.1], [10.0, 10.0], cm)
    assert c.alerts == 0 and c.threshold == math.inf and c.net_benefit == 0.0
    tied = E.cost_optimal_threshold([1, 0, 0], [0.5, 0.5, 0.5], [100.0, 1.0, 1.0], CostModel(1.0, 0.0))
    assert tied.alerts in (0, 3)  # never half of a tie


def test_cost_optimal_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        E.cost_optimal_threshold([], [], [])
    with pytest.raises(ValueError):
        E.cost_optimal_threshold([1, 0], [0.1, np.nan], [1.0, 1.0])
    with pytest.raises(ValueError):
        E.cost_optimal_threshold([1, 0], [0.1, 0.2], [1.0])


# --- windows ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim():
    df = make("cnp_card_testing", seed=0, n_events=12_000)
    return df, build_features(df)


def test_expanding_backtest_grows_train_and_reports_each_window(sim):
    df, X = sim
    r = E.expanding_backtest(df, X, GradientBoosting, test_days=20, n_windows=3, min_train_days=60)
    assert r["window"].tolist() == [0, 1, 2]
    assert (r["mode"] == "expanding").all()
    assert r["n_train"].is_monotonic_increasing and r["n_train"].nunique() == 3
    assert {"auc", "recall_at_budget"} <= set(r.columns)


def test_rolling_backtest_trains_on_a_bounded_window(sim):
    df, X = sim
    exp = E.expanding_backtest(df, X, GradientBoosting, test_days=20, n_windows=3, min_train_days=60)
    roll = E.rolling_backtest(df, X, GradientBoosting, train_days=60, test_days=20, n_windows=3)
    assert (roll["n_train"].to_numpy() <= exp["n_train"].to_numpy()).all()
    assert roll["n_train"].iloc[-1] < exp["n_train"].iloc[-1]  # the old events really were dropped


def test_backtest_failure_cases(sim):
    df, X = sim
    with pytest.raises(ValueError, match="positive"):
        E.expanding_backtest(df, X, GradientBoosting, test_days=0)
    with pytest.raises(ValueError, match="train_days"):
        E.rolling_backtest(df, X, GradientBoosting, train_days=0)
    with pytest.raises(ValueError, match="no window"):
        E.expanding_backtest(df, X, GradientBoosting, min_train_days=100_000)


def test_honest_split_train_start_drops_old_events(sim):
    df, _ = sim
    t = df["event_time"].astype("int64").to_numpy() / 1e9
    cut = float(np.quantile(t, 0.6))
    full = E.honest_split(df, cutoff=cut)
    rolled = E.honest_split(df, cutoff=cut, train_start=cut - 30 * DAY)
    assert len(rolled.train_idx) < len(full.train_idx)
    assert (t[rolled.train_idx] >= cut - 30 * DAY).all()
    pd.testing.assert_series_equal(pd.Series(rolled.test_idx), pd.Series(full.test_idx))
