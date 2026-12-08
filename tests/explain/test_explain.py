"""Reason codes from tree contributions: additivity, ordering, tables, the detector entry point."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel.detectors import ScoreView, TrainView
from fraudkernel.detectors.adapter import FitScoreAdapter
from fraudkernel.detectors.baselines import GradientBoosting, HandRules
from fraudkernel.explain import (
    ReasonTable,
    ReasonTableRule,
    booster_of,
    default_code,
    explain_detector,
    reason_codes,
    tree_contributions,
)
from fraudkernel.schema import ReasonCode

lgb = pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 1500
    X = pd.DataFrame(
        {
            "amount": rng.lognormal(3, 1, n),
            "account_id_cnt_1h": rng.poisson(1.0, n).astype(float),
            "device_id_amt_ratio": rng.gamma(2.0, 1.0, n),
            "noise": rng.normal(size=n),
        }
    )
    X.loc[rng.random(n) < 0.1, "noise"] = np.nan
    z = 0.8 * X["account_id_cnt_1h"] + 0.4 * X["device_id_amt_ratio"] + 0.002 * X["amount"] - 3.0
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y


@pytest.fixture(scope="module")
def model(data):
    X, y = data
    return lgb.LGBMClassifier(n_estimators=40, num_leaves=8, random_state=0, n_jobs=1, verbose=-1).fit(X.to_numpy("float64"), y)


def test_contributions_plus_bias_equal_the_raw_margin(model, data):
    X, _ = data
    booster = model.booster_
    contrib, bias = tree_contributions(booster, X)
    raw = booster.predict(X.to_numpy("float64"), raw_score=True)
    assert list(contrib.columns) == list(X.columns)
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy() + bias, raw, atol=1e-9)


def test_reason_codes_are_positive_sorted_and_capped(model, data):
    X, _ = data
    out = reason_codes(model.booster_, X.iloc[:200], top_k=2)
    assert len(out) == 200
    assert any(len(r) == 2 for r in out)
    for row in out:
        assert len(row) <= 2
        assert all(isinstance(r, ReasonCode) and r.contribution > 0 for r in row)
        assert [r.contribution for r in row] == sorted((r.contribution for r in row), reverse=True)
        assert len({r.feature for r in row}) == len(row)


def test_top_reason_is_the_largest_positive_contribution(model, data):
    X, _ = data
    sub = X.iloc[:100]
    contrib, _ = tree_contributions(model.booster_, sub)
    out = reason_codes(model.booster_, sub, top_k=1)
    for i, row in enumerate(out):
        best = contrib.iloc[i].max()
        if best > 0:
            assert row[0].feature == contrib.iloc[i].idxmax()
            assert row[0].contribution == pytest.approx(best)
        else:
            assert row == []


def test_ties_break_by_feature_name():
    # a booster stand-in whose contributions tie exactly: names decide, whatever the column order
    class Tie:
        def predict(self, arr, pred_contrib=False):
            return np.tile([1.0, 1.0, 1.0, 0.5], (len(arr), 1))

    X = pd.DataFrame({"zeta": [0.0, 1.0], "alpha": [0.0, 1.0], "mid": [0.0, 1.0]})
    out = reason_codes(Tie(), X, top_k=3)
    assert [r.feature for r in out[0]] == ["alpha", "mid", "zeta"]
    assert out[0] == out[1]


def test_nan_inputs_are_not_filled(model, data):
    X, _ = data
    sub = X[X["noise"].isna()].iloc[:20]
    assert len(sub) > 0
    contrib, bias = tree_contributions(model.booster_, sub)
    np.testing.assert_allclose(
        contrib.sum(axis=1).to_numpy() + bias, model.booster_.predict(sub.to_numpy("float64"), raw_score=True), atol=1e-9
    )


def test_table_codes_descriptions_and_fallback(model, data):
    X, _ = data
    table = ReasonTable(
        [
            ReasonTableRule(r"_cnt_1h$", "EVENT_COUNT_1H", "Many events from this entity in the last hour"),
            {"pattern": "^amount$", "code": "AMOUNT"},
        ]
    )
    assert table.lookup("account_id_cnt_1h") == ("EVENT_COUNT_1H", "Many events from this entity in the last hour")
    assert table.lookup("amount") == ("AMOUNT", None)
    assert table.lookup("device_id_amt_ratio") == ("DEVICE_ID_AMT_RATIO", None)
    out = reason_codes(model.booster_, X.iloc[:300], top_k=3, table=table)
    seen = {(r.feature, r.code) for row in out for r in row}
    assert ("account_id_cnt_1h", "EVENT_COUNT_1H") in seen
    assert ("device_id_amt_ratio", "DEVICE_ID_AMT_RATIO") in seen


def test_default_code_and_bad_rules():
    assert default_code("ip_id_distinct_account_id") == "IP_ID_DISTINCT_ACCOUNT_ID"
    assert default_code("rail-ACH.2") == "RAIL_ACH_2"
    with pytest.raises(ValueError):
        ReasonTableRule("(", "X")
    with pytest.raises(ValueError):
        ReasonTableRule("a", "")
    with pytest.raises(ValueError):
        ReasonTableRule("a" * 201, "X")


def test_edge_arguments(model, data):
    X, _ = data
    assert reason_codes(model.booster_, X.iloc[:0]) == []
    assert reason_codes(model.booster_, X.iloc[:5], top_k=0) == [[]] * 5
    with pytest.raises(ValueError):
        reason_codes(model.booster_, X.iloc[:5], top_k=-1)
    with pytest.raises(ValueError):
        reason_codes(model.booster_, X.iloc[:5, :2])  # wrong column count


def test_booster_of_finds_the_booster(model):
    assert booster_of(model) is model.booster_
    assert booster_of(model.booster_) is model.booster_
    with pytest.raises(NotImplementedError):
        booster_of(HandRules())


def _views(X, y):
    ev = pd.DataFrame({"event_id": np.arange(len(X))})
    return TrainView(events=ev, labels=y, X=X, cutoff=0.0), ScoreView(events=ev, X=X)


def test_explain_detector_on_the_adapter_and_after_save_load(data, tmp_path):
    X, y = data
    train, view = _views(X, y)
    det = FitScoreAdapter(GradientBoosting(seed=0, n_estimators=30)).fit(train)
    out = explain_detector(det, ScoreView(events=view.events.iloc[:50], X=X.iloc[:50]), top_k=3)
    assert len(out) == 50 and any(out)
    directory = det.save(tmp_path / "gb")
    loaded = type(det).load(directory) if hasattr(type(det), "load") else None
    if loaded is not None:
        again = explain_detector(loaded, ScoreView(events=view.events.iloc[:50], X=X.iloc[:50]), top_k=3)
        assert again == out


def test_explain_is_not_overridden_on_detectors():
    # the benchmark runner switches explanation metrics on when a detector overrides explain
    from fraudkernel.detectors.base import BaseDetector

    assert FitScoreAdapter.explain is BaseDetector.explain


def test_single_class_model_gives_empty_lists(data):
    X, _ = data
    train, view = _views(X, np.zeros(len(X), dtype=int))
    det = FitScoreAdapter(GradientBoosting(seed=0, n_estimators=5)).fit(train)
    assert explain_detector(det, view) == [[] for _ in range(len(X))]


def test_missing_features_and_fallback(data, monkeypatch):
    X, y = data
    _, view = _views(X, y)
    with pytest.raises(ValueError):
        explain_detector(FitScoreAdapter(GradientBoosting()), ScoreView(events=view.events, X=None))
    fallback = GradientBoosting(seed=0, n_estimators=5)
    fallback._keep = list(X.columns)  # what the scikit-learn fallback sets
    fallback.model = object()
    with pytest.raises(NotImplementedError):
        explain_detector(FitScoreAdapter(fallback), view)
    with pytest.raises(NotImplementedError):
        explain_detector(FitScoreAdapter(HandRules()), view)
