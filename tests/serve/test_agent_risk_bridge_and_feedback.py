"""Tests for FraudKernelRiskBridge, POST /v1/agent-risk/score, policy-aware scoring, and live label feedback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("jinja2")

from fastapi.testclient import TestClient  # noqa: E402
from serve_helpers import KEY, ConstScorer  # noqa: E402

from fraudkernel.eval.conformal import ConformalRiskController  # noqa: E402
from fraudkernel.features import FeatureSpec  # noqa: E402
from fraudkernel.policy import PolicyBundle, load_demo_policy  # noqa: E402
from fraudkernel.schema import AgentRiskResponse, Event, ReasonCode, Score  # noqa: E402
from fraudkernel.serve import (  # noqa: E402
    AlertStore,
    BridgeAssessment,
    DecisionLog,
    DecisionService,
    FraudKernelRiskBridge,
    IncrementalFeatureProvider,
    create_app,
    fit_demo_scorer,
)

H = {"X-API-Key": KEY}


def _proposal(pid: str = "prop_100", *, amount: float = 1250.0, ts: str = "2026-03-01T12:00:00Z") -> dict:
    return {
        "proposal_id": pid,
        "timestamp": ts,
        "tool_name": "create_payout",
        "agent_id": "agent_ops_1",
        "session_id": "sess_42",
        "account_id": "acct_77",
        "payee_id": "payee_99",
        "amount": amount,
        "currency": "USD",
        "destination_corridor": "US",
    }


def _telemetry(*, ato_risk: float = 0.85, sanctioned: bool = True) -> dict:
    return {
        "snapshot_id": "snap_1",
        "account_balance": 9000.0,
        "payee_age_seconds": 300,
        "account_ato_risk": ato_risk,
        "payee_sanctioned": sanctioned,
    }


class _ReasonScorer(ConstScorer):
    def __init__(self, value: float = 0.82) -> None:
        super().__init__(value)
        self._val = value

    def score_event(self, event: Event) -> Score:
        return Score(
            event_id=event.event_id,
            score=self._val,
            reasons=[ReasonCode(code="VELOCITY_1H", feature="account_id_cnt_1h", contribution=0.45)],
            model_version=self.model_version,
            policy_version=None,
        )


def test_bridge_in_process_score_proposal_and_decimal_assessment():
    policy = load_demo_policy()
    bridge = FraudKernelRiskBridge(_ReasonScorer(0.95), policy=policy)

    resp = bridge.score_proposal(_proposal(), _telemetry())
    assert isinstance(resp, AgentRiskResponse)
    assert resp.score == pytest.approx(0.95)
    assert resp.risk_score == "0.9500"
    assert resp.recommended_action == "decline"
    assert resp.policy_version == policy.version
    assert "VELOCITY_1H" in resp.reason_codes
    assert "HIGH_ACCOUNT_ATO_RISK" in resp.signals
    assert "SANCTIONED_PAYEE_SIGNAL" in resp.signals
    assert resp.latency_us is not None and resp.latency_us >= 0.0

    # Duck-typed RiskSignalProvider interface (with foreign 3rd positional policy ignored safely)
    foreign_policy = SimpleNamespace(policy_id="external_guard_policy")
    assessment = bridge.score(_proposal("prop_101"), _telemetry(ato_risk=0.1, sanctioned=False), foreign_policy)
    assert isinstance(assessment, BridgeAssessment)
    assert assessment.score == Decimal("0.9500")
    assert assessment.signals == ["VELOCITY_1H"]
    assert assessment.provider == "fraudkernel"
    assert assessment.metadata["policy_version"] == policy.version
    roundtrip = assessment.to_response()
    assert roundtrip.risk_score == "0.9500" and roundtrip.recommended_action == "decline"


def test_bridge_with_conformal_controller_and_unbounded_score_clamping():
    rng = np.random.default_rng(7)
    cal_y = np.zeros(400, dtype=int)
    cal_scores = rng.uniform(0.0, 0.5, size=400)
    ctrl = ConformalRiskController(alpha_decline=0.01, alpha_review=0.05, alpha_step_up=0.15).fit(cal_scores, cal_y)

    high_bridge = FraudKernelRiskBridge(_ReasonScorer(1.42), conformal=ctrl)
    resp = high_bridge.score_proposal(_proposal("prop_high"))
    assert resp.score == 1.0
    assert resp.risk_score == "1.0000"
    assert resp.recommended_action == "decline"
    assert "CONFORMAL_DECLINE" in resp.signals
    assert resp.metadata["raw_score"] == pytest.approx(1.42)
    assert "conformal_p_legit" in resp.metadata and resp.metadata["conformal_p_legit"] <= 0.01

    low_bridge = FraudKernelRiskBridge(_ReasonScorer(-0.2), conformal=ctrl)
    low = low_bridge.score_proposal(_proposal("prop_low"))
    assert low.score == 0.0 and low.recommended_action == "approve"


def test_http_agent_risk_endpoint_accepts_telemetry_snapshot_and_flat_payloads(tmp_path):
    policy = load_demo_policy()
    scorer = _ReasonScorer(0.88)
    svc = DecisionService(
        scorer,
        store=AlertStore(),
        decision_log=DecisionLog(tmp_path / "decisions.jsonl"),
        alert_threshold=0.5,
        policy=policy,
    )
    client = TestClient(create_app(scorer, api_keys=[KEY], service=svc, max_body_bytes=4096))

    # Auth enforced
    assert client.post("/v1/agent-risk/score", json={"proposal": _proposal()}).status_code == 401

    # 1. FraudKernelHTTPProvider envelope ("telemetry")
    r1 = client.post(
        "/v1/agent-risk/score",
        json={"proposal": _proposal("p_tel"), "telemetry": _telemetry()},
        headers=H,
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["risk_score"] == "0.8800"
    assert body1["recommended_action"] == policy.decide(0.88).action
    assert "HIGH_ACCOUNT_ATO_RISK" in body1["signals"]
    assert body1["policy_version"] == policy.version

    # Idempotent retry returns identical score and counts duplicate
    r1_dup = client.post(
        "/v1/agent-risk/score",
        json={"proposal": _proposal("p_tel"), "telemetry": _telemetry()},
        headers=H,
    )
    assert r1_dup.status_code == 200 and r1_dup.json()["event_id"] == body1["event_id"]
    assert svc.stats()["duplicates"] == 1

    # Conflicting content for same proposal_id -> 409
    r1_conflict = client.post(
        "/v1/agent-risk/score",
        json={"proposal": _proposal("p_tel", amount=9999.0), "telemetry": _telemetry()},
        headers=H,
    )
    assert r1_conflict.status_code == 409

    # 2. RiskernelEnterpriseClient envelope ("snapshot") with Bearer auth
    r2 = client.post(
        "/v1/agent-risk/score",
        json={"proposal": _proposal("p_snap"), "snapshot": _telemetry(ato_risk=0.2, sanctioned=False)},
        headers={"Authorization": f"Bearer {KEY}"},
    )
    assert r2.status_code == 200 and r2.json()["score"] == pytest.approx(0.88)

    # 3. Flat proposal body (no wrapper)
    r3 = client.post("/v1/agent-risk/score", json=_proposal("p_flat"), headers=H)
    assert r3.status_code == 200 and r3.json()["score"] == pytest.approx(0.88)

    # 4. Validation & error handling
    assert client.post("/v1/agent-risk/score", content=b"not json", headers=H).status_code == 422
    assert client.post("/v1/agent-risk/score", json=[1, 2, 3], headers=H).status_code == 422
    assert client.post("/v1/agent-risk/score", json={"proposal": "bad"}, headers=H).status_code == 422
    bad_tel = {"proposal": _proposal("p_bad"), "telemetry": "bad"}
    assert client.post("/v1/agent-risk/score", json=bad_tel, headers=H).status_code == 422
    assert client.post("/v1/agent-risk/score", json={"proposal": {"proposal_id": "missing"}}, headers=H).status_code == 422
    # P1-FK4: negative amount and non-dict metadata._wire_extra return 422 (never clamped, never 500)
    assert client.post("/v1/agent-risk/score", json={"proposal": _proposal("p_neg", amount=-5.0)}, headers=H).status_code == 422
    bad_meta_prop = {**_proposal("p_bmeta"), "metadata": {"_wire_extra": "bad"}, "extra_key": 1}
    assert client.post("/v1/agent-risk/score", json={"proposal": bad_meta_prop}, headers=H).status_code == 422
    assert client.post("/v1/agent-risk/score", content=b"x" * 5000, headers=H).status_code == 413

    # Alerts and decision log recorded
    assert svc.store.counts()["open"] == 3
    assert len((tmp_path / "decisions.jsonl").read_text().splitlines()) == 3


def test_policy_aware_detector_scorer_and_live_label_feedback(tmp_path):
    policy = PolicyBundle.model_validate(
        {
            "version": "custom-policy-v1",
            "decisions": [
                {"min_score": 0.9, "action": "decline"},
                {"min_score": 0.5, "action": "review"},
            ],
            "default_action": "approve",
            "reason_codes": [
                {"pattern": "amount|amt", "code": "CUSTOM_AMT", "description": "Amount signal"},
                {"pattern": "cnt_|n_prior|secs_", "code": "CUSTOM_VEL", "description": "Velocity signal"},
                {"pattern": ".*", "code": "CUSTOM_OTHER", "description": "Other signal"},
            ],
        }
    )
    scorer = fit_demo_scorer("cnp_card_testing", seed=0, n_events=2500, use_labels=True, policy=policy)
    assert scorer.policy_version == "custom-policy-v1"
    assert isinstance(scorer.provider, IncrementalFeatureProvider)
    assert scorer.provider.spec.use_labels is True
    assert "account_id_known_fraud" in scorer.provider.columns

    svc = DecisionService(scorer, store=AlertStore(), alert_threshold=0.0, policy=policy)
    client = TestClient(create_app(scorer, api_keys=[KEY], service=svc))

    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    ev1 = Event(event_id=1001, event_time=t0, account_id=505, device_id=707, event_type="payment", rail="card_cnp", amount=250.0)
    s1 = svc.score(ev1)
    assert s1.policy_version == "custom-policy-v1"
    assert s1.reasons and all(r.code.startswith("CUSTOM_") for r in s1.reasons)

    alerts = client.get("/v1/alerts", headers=H).json()
    aid = alerts[0]["id"]

    # Reject bad label_time (bool, bad ISO string, empty string, NaN) BEFORE mutating SQLite (P1-FK4a)
    for bad_lt in (True, "not-a-date", "", float("nan")):
        if isinstance(bad_lt, float):
            r_bad = client.post(
                f"/v1/alerts/{aid}/label",
                content=b'{"label": "fraud", "label_time": NaN}',
                headers={**H, "content-type": "application/json"},
            )
        else:
            r_bad = client.post(f"/v1/alerts/{aid}/label", json={"label": "fraud", "label_time": bad_lt}, headers=H)
        assert r_bad.status_code == 422
        assert client.get(f"/v1/alerts/{aid}", headers=H).json()["status"] == "open"
        assert svc.stats()["labels_fed_back"] == 0

    # Confirm fraud verdict via HTTP API -> feeds back into incremental engine
    r_lbl = client.post(f"/v1/alerts/{aid}/label", json={"label": "fraud"}, headers=H)
    assert r_lbl.status_code == 200 and r_lbl.json()["status"] == "fraud"
    assert svc.stats()["labels_fed_back"] == 1
    assert scorer.provider.n_labels_observed == 1

    # Re-labeling same alert fraud is idempotent (no duplicate feedback count)
    r_lbl2 = client.post(f"/v1/alerts/{aid}/label", json={"label": "fraud"}, headers=H)
    assert r_lbl2.status_code == 200
    assert svc.stats()["labels_fed_back"] == 1

    # A strictly later event for the same account now sees account_id_known_fraud == 1.0!
    ev2 = Event(
        event_id=1002,
        event_time=t0 + timedelta(minutes=10),
        account_id=505,
        device_id=707,
        event_type="payment",
        rail="card_cnp",
        amount=300.0,
    )
    feat_row = scorer.provider.features_for(ev2)
    assert float(feat_row["account_id_known_fraud"].iloc[0]) == pytest.approx(1.0)
    assert float(feat_row["device_id_known_fraud"].iloc[0]) == pytest.approx(1.0)


def test_incremental_provider_observe_label_edge_cases():
    spec_off = FeatureSpec(entities=("account_id",), use_labels=False, pair_features=False)
    p_off = IncrementalFeatureProvider(spec_off)
    assert p_off.observe_label(1, "fraud", "2026-03-01T12:00:00Z") is False
    assert p_off.observe_label(1, "legit", "2026-03-01T12:00:00Z") is False
    with pytest.raises(ValueError):
        p_off.observe_label(1, "maybe", "2026-03-01T12:00:00Z")
    with pytest.raises(ValueError):
        p_off.observe_label(1, True, "2026-03-01T12:00:00Z")  # type: ignore[arg-type]

    spec_on = FeatureSpec(entities=("account_id",), use_labels=True, pair_features=False)
    p_on = IncrementalFeatureProvider(spec_on)
    # Unknown event without entity fallback -> returns False rather than raising KeyError
    assert p_on.observe_label(999, 1, "2026-03-01T12:00:00Z") is False
    # With event dict fallback (post-restart scenario) -> records label cleanly
    assert p_on.observe_label(999, "fraud", "2026-03-01T12:00:00Z", event={"account_id": 88}) is True
    assert p_on.n_labels_observed == 1
    ev_later = Event(
        event_id=1000,
        event_time=datetime(2026, 3, 1, 13, 0, tzinfo=timezone.utc),
        account_id=88,
        event_type="payment",
        rail="card_cnp",
        amount=10.0,
    )
    row = p_on.features_for(ev_later)
    assert float(row["account_id_known_fraud"].iloc[0]) == pytest.approx(1.0)


def test_decision_service_policy_threshold_and_label_time_branches():
    policy = load_demo_policy()
    scorer = _ReasonScorer(0.85)
    scorer.suggested_threshold = None
    svc = DecisionService(scorer, store=AlertStore(), policy=policy)
    expected_min = min(float(r.min_score) for r in policy.decisions if r.action != "approve")
    assert svc.threshold == pytest.approx(expected_min)
    assert svc.stats()["policy_version"] == policy.version

    # Missing alert returns None; legit verdict does not feed back
    assert svc.label_alert(999999, "fraud") is None
    now = datetime.now(timezone.utc)
    ev = Event(event_id=2001, event_time=now, account_id=11, event_type="payment", rail="card_cnp", amount=100.0)
    svc.score(ev)
    aid = svc.store.list("open", 10)[0]["id"]
    assert svc.label_alert(aid, "legit")["status"] == "legit"  # type: ignore[index]
    assert svc.stats()["labels_fed_back"] == 0

    # Explicit label_time & live-clock resolution helpers
    assert svc._resolve_label_time(1234.5, None, None) == 1234.5
    live_ts = now.isoformat(timespec="seconds")
    assert svc._resolve_label_time(None, live_ts, SimpleNamespace(engine=SimpleNamespace(latest_time=now.timestamp()))) == live_ts
    assert isinstance(svc._resolve_label_time(None, None, None), str)
