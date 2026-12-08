"""Tests for Layer-0 autonomous agent bridge schemas and deterministic Event projection."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from fraudkernel.schema import (
    TOOL_EVENT_TYPES,
    TOOL_RAILS,
    AgentRiskResponse,
    AgentTelemetryContext,
    AgentToolProposal,
    Event,
    ReasonCode,
    deterministic_int_id,
    json_schemas,
    proposal_to_event,
)


def test_deterministic_int_id_matches_sha256_52bit_contract():
    assert deterministic_int_id("account", None) == -1
    assert deterministic_int_id("account", "") == -1

    raw = "acct_9941"
    digest = hashlib.sha256(f"account\x1f{raw}".encode()).digest()
    expected = int.from_bytes(digest[:7], "big") & ((1 << 52) - 1)
    assert deterministic_int_id("account", raw) == expected
    assert 0 < expected < (1 << 52)
    assert deterministic_int_id("account", raw) != deterministic_int_id("payee", raw)


def test_schemas_are_strict_and_registered_in_json_schemas():
    schemas = json_schemas()
    for name in ("AgentToolProposal", "AgentTelemetryContext", "AgentRiskResponse"):
        assert name in schemas
        assert schemas[name].get("additionalProperties") is False

    with pytest.raises(ValidationError):
        AgentToolProposal(proposal_id="p1", tool_name="create_payout", amount=10.0, unexpected=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        AgentTelemetryContext(account_balance=100.0, rogue=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        AgentRiskResponse(event_id=1, score=1.5, risk_score="1.5000", model_version="v1")


def test_from_wire_folds_forward_compat_fields_and_accepts_duck_typed_objects():
    raw_prop = {
        "proposal_id": "prop_42",
        "timestamp": "2026-03-01T12:00:00Z",
        "tool_name": "create_payout",
        "amount": "250.50",
        "currency": " eur ",
        "account_id": "acct_1",
        "agent_id": "agent_a",
        "session_id": "sess_9",
        "payee_id": "payee_7",
        "future_field": "kept_in_metadata",
    }
    prop = AgentToolProposal.from_wire(raw_prop)
    assert prop.currency == "EUR"
    assert prop.amount == pytest.approx(250.50)
    assert prop.metadata["_wire_extra"]["future_field"] == "kept_in_metadata"
    assert AgentToolProposal.from_wire(prop) is prop

    # Negative, bool, None, or non-finite amounts are rejected (never silently clamped)
    with pytest.raises(ValidationError):
        AgentToolProposal.from_wire({**raw_prop, "amount": -12.0})
    for bad in (True, None, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            AgentToolProposal.from_wire({**raw_prop, "amount": bad})

    # Caller metadata and _wire_extra are never mutated; non-mapping metadata/_wire_extra fail cleanly
    caller_extra = {"orig": 1}
    caller_meta = {"tag": "a", "_wire_extra": caller_extra}
    prop2 = AgentToolProposal.from_wire({**raw_prop, "metadata": caller_meta, "extra2": "b"})
    assert caller_extra == {"orig": 1}
    assert caller_meta == {"tag": "a", "_wire_extra": {"orig": 1}}
    assert prop2.metadata["_wire_extra"] == {"orig": 1, "future_field": "kept_in_metadata", "extra2": "b"}

    with pytest.raises(ValueError, match="metadata must be a mapping"):
        AgentToolProposal.from_wire({**raw_prop, "metadata": "not_a_dict"})
    with pytest.raises(ValueError, match="_wire_extra must be a mapping"):
        AgentToolProposal.from_wire({**raw_prop, "metadata": {"_wire_extra": ["bad"]}})

    # Plain object (__dict__) and duck-typed model_dump() object
    ns = SimpleNamespace(
        snapshot_id="snap_1",
        captured_at=datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc),
        account_balance="1200.00",
        credit_limit=5000,
        order_amount="400.00",
        already_refunded=0,
        account_ato_risk="0.82",
        payee_age_seconds=120,
        payee_sanctioned=True,
        extra_flag="yes",
    )
    tel = AgentTelemetryContext.from_wire(ns)
    assert tel.account_balance == pytest.approx(1200.0)
    assert tel.order_amount == pytest.approx(400.0)
    assert tel.account_ato_risk == pytest.approx(0.82)
    assert tel.payee_sanctioned is True
    assert tel.metadata["_wire_extra"]["extra_flag"] == "yes"
    assert AgentTelemetryContext.from_wire(tel) is tel

    class _Dumping:
        def model_dump(self, mode: str = "json"):
            return {"proposal_id": "prop_dump", "tool_name": "initiate_wire", "amount": 900.0}

    dumped = AgentToolProposal.from_wire(_Dumping())
    assert dumped.proposal_id == "prop_dump"

    with pytest.raises(TypeError):
        AgentToolProposal.from_wire(12345)


def test_proposal_to_event_maps_all_tools_rails_and_counterparty_types():
    for tool_name, expected_type in TOOL_EVENT_TYPES.items():
        ev = proposal_to_event(
            {
                "proposal_id": f"p_{tool_name}",
                "timestamp": "2026-03-01T12:00:00",  # naive UTC
                "tool_name": tool_name,
                "amount": 100.0,
                "user_id": "usr_1",
                "agent_id": "ag_1",
                "session_id": "s_1",
                "payee_id": "py_1",
                "destination_corridor": "gb",
            },
            {"account_ato_risk": 0.45, "payee_age_seconds": 600},
        )
        assert isinstance(ev, Event)
        assert ev.event_type == expected_type
        assert ev.rail == TOOL_RAILS[tool_name]
        assert ev.channel == "ai_agent"
        assert ev.counterparty_type == "payout_method"
        assert ev.extra["corridor"] == "GB"
        assert ev.extra["ato_risk"] == pytest.approx(0.45)
        assert ev.extra["payee_age_s"] == pytest.approx(600.0)
        assert ev.event_time.tzinfo == timezone.utc

    # Fallback rail & counterparty_type precedence: order_id -> merchant, destination_account -> external, none -> none
    ev_order = proposal_to_event(
        {"proposal_id": "p_ord", "tool_name": "custom_tool", "amount": 50.0, "order_id": "ord_1"},
        default_rail="ach",
    )
    assert ev_order.event_type == "payment" and ev_order.rail == "ach" and ev_order.counterparty_type == "merchant"

    ev_dest = proposal_to_event(
        {"proposal_id": "p_dst", "tool_name": "custom_tool", "amount": 50.0, "destination_account": "iban_1"}
    )
    assert ev_dest.counterparty_type == "external"

    ev_none = proposal_to_event({"proposal_id": "p_none", "tool_name": "custom_tool", "amount": 50.0})
    assert ev_none.counterparty_type == "none" and ev_none.counterparty_id == -1


def test_agent_risk_response_round_trip():
    rc = ReasonCode(code="VELOCITY_SPIKE", feature="account_id_cnt_1h", contribution=0.42)
    resp = AgentRiskResponse(
        event_id=123,
        score=0.8123,
        risk_score="0.8123",
        signals=["VELOCITY_SPIKE"],
        reason_codes=["VELOCITY_SPIKE"],
        reasons=[rc],
        recommended_action="decline",
        model_version="gb-1",
        policy_version="demo-1",
        latency_us=240.5,
    )
    loaded = AgentRiskResponse.model_validate_json(resp.model_dump_json())
    assert loaded == resp
