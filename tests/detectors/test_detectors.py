"""Adapter behaviour, save/load round trip, baselines re-export identity, default methods."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

import fraudkernel.baselines as old
import fraudkernel.baselines.models as old_models
from fraudkernel.baselines import GradientBoosting, HandRules, IsolationForestBaseline, default_baselines
from fraudkernel.detectors import BaseDetector, FitScoreAdapter, ScoreView, TrainView, build_views, get
from fraudkernel.detectors import baselines as new
from fraudkernel.schema import RAIL_NAMES, Event, Score


@pytest.fixture(scope="module")
def views(task):
    return build_views(task, get("gradient_boosting").requires, include_raw=True)


def test_baselines_reexport_is_the_same_object():
    for n in ("GradientBoosting", "GradientBoostingTuned", "GradientBoostingRaw", "HandRules", "IsolationForestBaseline"):
        assert getattr(old, n) is getattr(new, n) is getattr(old_models, n)
    assert GradientBoosting is new.GradientBoosting
    assert default_baselines() == [HandRules, GradientBoosting, IsolationForestBaseline]


def test_adapter_scores_equal_the_plain_model_exactly(views):
    tv, sv = views
    direct = GradientBoosting(seed=3, n_estimators=30).fit(tv.X, tv.labels).score(sv.X)
    via = get("gradient_boosting", seed=3, n_estimators=30).fit(tv).score(sv)
    assert np.array_equal(direct, via)


def test_adapter_needs_features(views):
    tv, sv = views
    det = get("gradient_boosting", n_estimators=5)
    with pytest.raises(ValueError, match="TrainView.X is None"):
        det.fit(TrainView(tv.events, tv.labels, None, tv.cutoff))
    det.fit(tv)
    with pytest.raises(ValueError, match="ScoreView.X is None"):
        det.score(ScoreView(sv.events, None))


def test_gradient_boosting_save_load_round_trip_is_exact(views, tmp_path):
    tv, sv = views
    det = get("gradient_boosting", seed=2, n_estimators=40).fit(tv)
    before = det.score(sv)
    det.save(tmp_path / "gb")
    meta = json.loads((tmp_path / "gb" / "detector.json").read_text())
    assert meta["name"] == "gradient_boosting" and meta["params"] == {"seed": 2, "n_estimators": 40}
    assert (tmp_path / "gb" / "model.txt").read_text().startswith("tree")  # LightGBM text format, not a binary blob
    loaded = BaseDetector.load(tmp_path / "gb")
    assert isinstance(loaded, FitScoreAdapter) and loaded.get_params() == meta["params"]
    assert np.array_equal(before, loaded.score(sv))


def test_raw_and_tuned_variants_round_trip_too(views, tmp_path):
    tv, sv = views
    for name in ("gradient_boosting_raw", "gradient_boosting_tuned"):
        det = get(name, n_estimators=20).fit(tv)
        det.save(tmp_path / name)
        assert np.array_equal(det.score(sv), BaseDetector.load(tmp_path / name).score(sv))


def test_single_class_training_set_round_trips(views, tmp_path):
    tv, sv = views
    det = get("gradient_boosting", n_estimators=5).fit(TrainView(tv.events, np.zeros_like(tv.labels), tv.X, tv.cutoff))
    det.save(tmp_path / "c")
    assert np.array_equal(det.score(sv), BaseDetector.load(tmp_path / "c").score(sv))


def test_hand_rules_is_stateless_and_saves_params_only(views, tmp_path):
    tv, sv = views
    det = get("hand_rules", big_amount=500.0).fit(tv)
    det.save(tmp_path / "h")
    assert sorted(p.name for p in (tmp_path / "h").iterdir()) == ["detector.json"]
    loaded = BaseDetector.load(tmp_path / "h")
    assert loaded.get_params()["big_amount"] == 500.0 and np.array_equal(det.score(sv), loaded.score(sv))


def test_isolation_forest_refuses_to_save_instead_of_pickling(views, tmp_path):
    tv, _ = views
    det = get("isolation_forest", n_estimators=10).fit(tv)
    with pytest.raises(NotImplementedError, match="never pickled"):
        det.save(tmp_path / "iso")


def test_sklearn_fallback_refuses_to_save(views, tmp_path, monkeypatch):
    tv, _ = views
    det = get("gradient_boosting", n_estimators=5).fit(tv)
    det.inner._keep = ["amount"]  # what the scikit-learn fallback sets
    with pytest.raises(NotImplementedError, match="LightGBM"):
        det.save(tmp_path / "x")


def test_defaults_explain_update_and_abstract_base(views):
    tv, sv = views
    det = get("hand_rules")
    with pytest.raises(NotImplementedError, match="explain_detector"):
        det.explain(sv)
    assert det.update(tv) is det
    with pytest.raises(TypeError):
        BaseDetector()  # pyright: ignore[reportAbstractUsage]


def test_score_one_builds_a_one_row_view(views):
    tv, sv = views
    det = get("gradient_boosting", n_estimators=10).fit(tv)
    ev = Event(event_id=99, event_time=datetime(2024, 1, 1), account_id=1, event_type="payment", rail=RAIL_NAMES[0], amount=12.5)
    s = det.score_one(ev, state=sv.X.iloc[[0]])
    assert isinstance(s, Score) and s.event_id == 99 and 0.0 <= s.score <= 1.0
    assert s.model_version == "gradient_boosting-1" and s.reasons == []
    with pytest.raises(ValueError, match="needs point-in-time features"):
        det.score_one(ev)
