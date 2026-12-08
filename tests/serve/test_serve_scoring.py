"""The scoring seam: score one event, reasons, save and load. Serving-equals-batch lives in test_serve_m3fix.py."""

from __future__ import annotations

from datetime import timezone

import numpy as np
import pytest

from fraudkernel.detectors import BaseDetector
from fraudkernel.features import FeatureSpec
from fraudkernel.schema import ReasonCode, Requirements, Score
from fraudkernel.serve import DetectorScorer, IncrementalFeatureProvider

_TINY = FeatureSpec(entities=("account_id",), use_labels=False, pair_features=False)


def test_timezone_aware_event_time_scores_like_naive(events, make_scorer):
    aware = [e.model_copy(update={"event_time": e.event_time.replace(tzinfo=timezone.utc)}) for e in events[:3]]
    a, b = make_scorer(), make_scorer()
    for naive_ev, aware_ev in zip(events[:3], aware, strict=False):
        assert a.score_event(naive_ev).score == pytest.approx(b.score_event(aware_ev).score, abs=1e-12)


class _Explaining(BaseDetector):
    name = "stub_explaining"
    requires = Requirements(features=False, labels=False)

    def fit(self, train):
        return self

    def score(self, batch):
        return np.full(len(batch.events), 0.9)

    def explain(self, batch, top_k=3):
        return [[ReasonCode(code="R1", feature="amount", contribution=0.4)] for _ in range(len(batch.events))]


class _Silent(_Explaining):
    name = "stub_silent"
    explain = BaseDetector.explain  # the base class raises NotImplementedError


def test_reason_codes_pass_through_from_the_detector(events):
    sc = DetectorScorer(_Explaining(), IncrementalFeatureProvider(_TINY))
    s = sc.score_event(events[0])
    assert [r.code for r in s.reasons] == ["R1"] and s.score == pytest.approx(0.9)


def test_a_detector_without_explanations_gives_empty_reasons(events):
    s = DetectorScorer(_Silent(), IncrementalFeatureProvider(_TINY)).score_event(events[0])
    assert s.reasons == [] and isinstance(s, Score)


def test_save_and_load_round_trip_without_pickle(tmp_path, events, make_scorer):
    original = make_scorer()
    original.save(tmp_path / "model")
    files = [p.name for p in (tmp_path / "model").rglob("*") if p.is_file()]
    assert "serve.json" in files and not [f for f in files if f.endswith((".pkl", ".pickle", ".joblib"))]
    loaded = DetectorScorer.load(tmp_path / "model")
    fresh = make_scorer()
    for ev in events[:6]:
        assert loaded.score_event(ev).score == pytest.approx(fresh.score_event(ev).score, abs=1e-7)
    assert loaded.suggested_threshold == pytest.approx(original.suggested_threshold)


def test_demo_scorer_returns_non_empty_reason_codes(fitted, make_scorer, events):
    sc = make_scorer()
    per_event = [sc.score_event(e).reasons for e in events[:25]]
    reasons = [r for rs in per_event for r in rs]
    assert reasons, "the gradient boosting demo scorer must explain its scores"
    assert all(r.code and r.feature in fitted.provider.columns for r in reasons)  # type: ignore[attr-defined]
    assert all(len(rs) <= sc.top_k for rs in per_event)
