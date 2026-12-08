"""Tests for model-agnostic explainability (rules + baseline substitution) and deterministic SAR/SR 11-7 dossiers."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from fraudkernel.detectors import FitScoreAdapter, ScoreView, SklearnDetectorAdapter, TrainView
from fraudkernel.detectors.baselines import HandRules
from fraudkernel.explain import (
    ReasonTable,
    ReasonTableRule,
    explain_detector,
    explain_permutation_local,
    explain_rules,
    format_sar_dossier,
)
from fraudkernel.policy import Decision
from fraudkernel.schema import Event, ReasonCode, Score


def _sample_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": [25.0, 2500.0, 100.0],
            "log_amount": np.log1p([25.0, 2500.0, 100.0]),
            "account_id_cnt_1h": [0.0, 9.0, 1.0],
            "account_id_n_prior": [12.0, 0.0, 5.0],
            "device_id_distinct_account_id": [1.0, 6.0, 1.0],
            "account_id_amt_ratio": [1.0, 8.0, 1.2],
            "device_id_known_fraud": [0.0, 2.0, 0.0],
        }
    )


def test_explain_rules_matches_hand_rules_triggers_and_ordering():
    X = _sample_features()
    table = ReasonTable(
        [
            ReasonTableRule(r"_known_fraud$", "KNOWN_FRAUD_ENTITY", "Prior confirmed fraud on entity"),
            ReasonTableRule(r"_cnt_1h$", "VELOCITY_1H", "High 1-hour transaction count"),
        ]
    )
    reasons = explain_rules(X, top_k=3, table=table)
    assert len(reasons) == 3
    assert reasons[0] == []
    assert reasons[2] == []
    # Row 1 triggers known_fraud (weight 2.0) first, followed by weight 1.0 signals ordered by feature name.
    assert len(reasons[1]) == 3
    assert reasons[1][0].code == "KNOWN_FRAUD_ENTITY"
    assert reasons[1][0].contribution == pytest.approx(2.0)
    assert all(r.contribution > 0 for r in reasons[1])


def test_explain_permutation_local_identifies_risk_driving_features():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(
        {
            "velocity": rng.normal(0.0, 1.0, n),
            "amount_z": rng.normal(0.0, 1.0, n),
            "noise": rng.normal(0.0, 1.0, n),
        }
    )
    y = (2.0 * X["velocity"] + 1.5 * X["amount_z"] > 1.5).astype(int).to_numpy()
    clf = LogisticRegression(random_state=0).fit(X.to_numpy("float64"), y)

    probe = pd.DataFrame({"velocity": [5.0, -3.0], "amount_z": [0.0, 4.0], "noise": [0.1, 0.1]})
    out = explain_permutation_local(
        lambda df: clf.predict_proba(df.to_numpy("float64"))[:, 1],
        probe,
        baseline=X,
        top_k=2,
    )
    assert out[0][0].feature == "velocity"
    assert out[1][0].feature == "amount_z"
    # Deterministic on repeat call
    out2 = explain_permutation_local(
        lambda df: clf.predict_proba(df.to_numpy("float64"))[:, 1],
        probe,
        baseline={"velocity": 0.0, "amount_z": 0.0, "noise": 0.0},
        top_k=2,
    )
    assert out2[0][0].feature == "velocity"


def test_explain_detector_preserves_default_not_implemented_and_supports_allow_agnostic():
    X = _sample_features()
    ev = pd.DataFrame({"event_id": [1, 2, 3]})
    view = ScoreView(events=ev, X=X)

    hr = FitScoreAdapter(HandRules())
    with pytest.raises(NotImplementedError):
        explain_detector(hr, view)
    ag_hr = explain_detector(hr, view, allow_agnostic=True)
    assert len(ag_hr) == 3 and len(ag_hr[1]) == 3

    rng = np.random.default_rng(1)
    Xtr = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    ytr = (Xtr["a"] > 0.2).astype(int).to_numpy()
    sk = SklearnDetectorAdapter(LogisticRegression(random_state=0)).fit(
        TrainView(events=pd.DataFrame({"event_id": np.arange(100)}), labels=ytr, X=Xtr, cutoff=0.0)
    )
    sk_view = ScoreView(events=pd.DataFrame({"event_id": [101, 102]}), X=pd.DataFrame({"a": [4.0, -4.0], "b": [0.0, 0.0]}))
    with pytest.raises(NotImplementedError):
        explain_detector(sk, sk_view)
    ag_sk = explain_detector(sk, sk_view, allow_agnostic=True, baseline=Xtr)
    assert ag_sk[0][0].feature == "a" and ag_sk[1] == []


def test_format_sar_dossier_json_and_markdown_structure():
    ev = Event(
        event_id=42,
        event_time=datetime(2026, 5, 1, 14, 30, tzinfo=timezone.utc),
        account_id=777,
        device_id=88,
        ip_id=99,
        counterparty_id=123,
        counterparty_type="external",
        event_type="transfer",
        rail="instant",
        amount=4250.50,
    )
    score = Score(
        event_id=42,
        score=0.9412,
        reasons=[
            ReasonCode(
                code="RING_2HOP_FRAUD", feature="ring_2hop_known_fraud", contribution=1.85, description="Linked fraud account"
            ),
            ReasonCode(code="NEW_PAYEE", feature="is_new_counterparty_for_account", contribution=0.72),
        ],
        model_version="graph_ring_gbm-1",
        policy_version="demo-1",
    )
    dossier = format_sar_dossier(
        ev,
        score,
        decision=Decision(action="decline", threshold=0.90),
        ring_context={"ring_size": 5, "ring_2hop_known_fraud": 2},
    )
    assert dossier["dossier_version"] == 1
    assert dossier["event_id"] == 42
    assert dossier["recommended_action"] == "decline"
    assert dossier["decision_threshold"] == pytest.approx(0.90)
    assert len(dossier["top_reasons"]) == 2
    assert "RING_2HOP_FRAUD" in dossier["narrative"]
    assert "#### Top Risk Drivers" in dossier["markdown"]
    assert "#### Entity Ring Context" in dossier["markdown"]

    # Empty-reasons fallback path
    bare = format_sar_dossier(ev.model_dump(mode="json"), Score(event_id=42, score=0.1, model_version="m-1"))
    assert bare["recommended_action"] == "review"
    assert "No positive feature attributions" in bare["markdown"]
    from_dict = format_sar_dossier(
        ev.model_dump(mode="json"),
        score,
        decision={"action": "step_up", "threshold": 0.5},
    )
    assert from_dict["recommended_action"] == "step_up" and from_dict["decision_threshold"] == 0.5


def test_agnostic_explain_edge_and_error_cases():
    X = _sample_features()
    assert explain_rules(X.iloc[:0]) == []
    assert explain_rules(X, top_k=0) == [[], [], []]
    assert explain_rules(pd.DataFrame({"other": [1.0, 2.0]})) == [[], []]
    with pytest.raises(ValueError, match="top_k"):
        explain_rules(X, top_k=-1)

    assert explain_permutation_local(lambda df: np.zeros(len(df)), X.iloc[:0]) == []
    assert explain_permutation_local(lambda df: np.zeros(len(df)), X, top_k=0) == [[], [], []]
    with pytest.raises(ValueError, match="top_k"):
        explain_permutation_local(lambda df: np.zeros(len(df)), X, top_k=-1)
    with pytest.raises(ValueError, match="shape"):
        explain_permutation_local(lambda df: np.zeros(1), X)

    # Baseline missing a column or all-NaN column falls back to 0.0 cleanly.
    X_nan = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
    res = explain_permutation_local(
        lambda df: df["b"].fillna(0.0).to_numpy("float64"),
        X_nan,
        baseline=pd.DataFrame({"a": [np.nan]}),
        top_k=2,
    )
    assert len(res) == 2 and res[0][0].feature == "b"

    # explain_detector(allow_agnostic=True) raises ValueError when X is None.
    with pytest.raises(ValueError, match="ScoreView.X is None"):
        explain_detector(
            FitScoreAdapter(HandRules()), ScoreView(events=pd.DataFrame({"event_id": [1]}), X=None), allow_agnostic=True
        )
