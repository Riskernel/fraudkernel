import math

import numpy as np
import pandas as pd
import pytest
from toy import DAY, toy_world

from fraudkernel.eval import (
    alert_mask,
    auc,
    compare_protocols,
    dollar_recall,
    fp_per_tp,
    honest_split,
    per_event_scoring_time,
    random_split,
    recall_at_budget,
    recall_by_typology,
)


def test_recall_at_budget_hand_computed():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8])
    assert recall_at_budget(y, s, 0.2) == pytest.approx(2 / 3)  # top 2 = idx 0, 9
    assert fp_per_tp(y, s, 0.2) == 0.0
    assert fp_per_tp(y, s, 0.3) == pytest.approx(1 / 2)  # top 3 adds idx 3 (a false alert)
    assert recall_at_budget(y, s, 1.0) == 1.0


def test_dollar_recall_weights_by_amount():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.1, 0.5, 0.0])
    amount = np.array([10.0, 990.0, 5.0, 5.0])
    assert recall_at_budget(y, s, 0.25) == 0.5
    assert dollar_recall(y, s, amount, 0.25) == pytest.approx(0.01)


def test_recall_by_typology_splits_fraud_only():
    y = np.array([1, 1, 1, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2])
    typ = ["a", "a", "b", "legit"]
    assert recall_by_typology(y, s, typ, 0.5) == {"a": 1.0, "b": 0.0}


def test_failure_cases():
    with pytest.raises(ValueError):
        recall_at_budget([], [], 0.01)
    with pytest.raises(ValueError):
        recall_at_budget([1, 0], [0.1], 0.01)
    with pytest.raises(ValueError):
        recall_at_budget([1, 0], [0.1, 0.2], 0.0)
    with pytest.raises(ValueError):
        recall_at_budget([1, 0], [np.nan, 0.2], 0.5)
    assert math.isnan(recall_at_budget([0, 0, 0], [0.1, 0.2, 0.3], 0.5))  # no fraud
    assert math.isnan(auc([0, 0], [0.1, 0.2]))
    assert fp_per_tp([1, 0, 0], [0.0, 0.9, 0.8], 0.34) == math.inf
    assert alert_mask(np.zeros(5), 0.01).sum() == 1  # at least one alert


def test_ties_are_deterministic():
    s = np.zeros(10)
    assert np.array_equal(alert_mask(s, 0.3), alert_mask(s, 0.3))


def test_honest_split_hides_labels_that_matured_after_cutoff():
    df = toy_world()
    sp = honest_split(df, cutoff=10 * DAY)
    t = df["event_time"].to_numpy()
    assert (t[sp.train_idx] < 10 * DAY).all() and (t[sp.test_idx] >= 10 * DAY).all()
    lt = df["label_time"].to_numpy()[sp.train_idx]
    obs = df["observed_label"].fillna(0).to_numpy()[sp.train_idx]
    immature = ~np.isfinite(lt) | (lt > 10 * DAY)
    assert (sp.y_train[immature] == 0).all()
    visible_pos = (~immature) & (obs == 1)
    assert sp.y_train[visible_pos].sum() == visible_pos.sum() > 0
    # no training label matured after the cutoff
    assert (lt[sp.y_train == 1] <= 10 * DAY).all()


def test_honest_split_guards():
    df = toy_world(300)
    with pytest.raises(ValueError):
        honest_split(df, cutoff=-1.0)
    with pytest.raises(ValueError):
        honest_split(df, cutoff=1e12)
    g = honest_split(df, cutoff=10 * DAY, gap=5 * DAY)
    assert (df["event_time"].to_numpy()[g.test_idx] >= 15 * DAY).all()


def test_naive_split_is_leaky_by_construction():
    df = toy_world()
    sp = random_split(df, test_size=0.3, seed=1)
    assert len(set(sp.train_idx) & set(sp.test_idx)) == 0
    t = df["event_time"].to_numpy()
    assert t[sp.train_idx].max() > t[sp.test_idx].min()  # trains on the future
    assert np.array_equal(sp.train_idx, random_split(df, 0.3, seed=1).train_idx)
    assert not np.array_equal(sp.train_idx, random_split(df, 0.3, seed=2).train_idx)
    with pytest.raises(ValueError):
        random_split(df, test_size=1.5)


def test_scoring_time_uses_perf_counter(monkeypatch):
    import fraudkernel.eval.metrics as M

    ticks = iter(np.arange(0, 100, 0.001))
    monkeypatch.setattr(M.time, "perf_counter", lambda: next(ticks))
    X = pd.DataFrame({"a": np.arange(50.0)})
    r = per_event_scoring_time(lambda d: d["a"].to_numpy(), X, n_events=10)
    assert r["median_us"] == pytest.approx(1000.0, rel=1e-6)  # one 1 ms tick per timed call
    assert r["n"] == 10
    with pytest.raises(ValueError):
        per_event_scoring_time(lambda d: d, X.iloc[:0])


def test_compare_protocols_runs_both_and_reports_typology():
    from fraudkernel.baselines import HandRules
    from fraudkernel.features import build_features

    df = toy_world()
    X = build_features(df)
    res = compare_protocols(df, X, [HandRules], timing_events=20)
    assert set(res["protocol"]) == {"naive_random", "honest_time", "honest_exclude", "matured_labels", "oracle"}
    assert {"recall[card_testing]", "recall[ato_payout]", "score_us_median"} <= set(res.columns)
    assert res["score_us_median"].gt(0).all()
