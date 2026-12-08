"""Typed contracts bridging autonomous financial agent proposals (e.g. ``guardkernel``) onto ``fraudkernel`` events.

All models stay strictly in Layer 0 (importing only ``fraudkernel.schema.models``) and require zero dependency on
external agent-guardrail packages. Entity identifiers are hashed deterministically with SHA-256 into 52-bit positive
integers (within ``Event``'s ``MAX_ID = 2**53`` bound), matching ``guardkernel``'s bridge convention bit for bit.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, field_validator

from .models import MAX_AMOUNT, Event, Rail, ReasonCode, _check_time, _Model

__all__ = [
    "TOOL_EVENT_TYPES",
    "TOOL_RAILS",
    "AgentRiskResponse",
    "AgentTelemetryContext",
    "AgentToolProposal",
    "deterministic_int_id",
    "proposal_to_event",
]

TOOL_EVENT_TYPES: dict[str, str] = {
    "issue_refund": "refund",
    "create_payout": "payout",
    "initiate_wire": "transfer",
    "adjust_credit_limit": "credit_limit_change",
    "issue_credit": "promo_claim",
    "change_payee": "beneficiary_add",
    "place_order": "payment",
    "rebalance_position": "transfer",
}

TOOL_RAILS: dict[str, Rail] = {
    "issue_refund": "card_cnp",
    "create_payout": "instant",
    "initiate_wire": "wire",
    "adjust_credit_limit": "card_cnp",
    "issue_credit": "wallet",
    "change_payee": "ach",
    "place_order": "instant",
    "rebalance_position": "wire",
}

_ActionName = Literal["approve", "step_up", "review", "decline"]


def deterministic_int_id(namespace: str, raw_id: str | None) -> int:
    """Map a string identifier to a stable positive 52-bit integer (``-1`` when empty or None)."""
    if not raw_id:
        return -1
    digest = hashlib.sha256(f"{namespace}\x1f{raw_id}".encode()).digest()
    val = int.from_bytes(digest[:7], "big") & ((1 << 52) - 1)
    return val if val > 0 else 1


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        res = dump(mode="json")
        if isinstance(res, dict):
            return res
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    raise TypeError(f"expected mapping or model object, got {type(obj).__name__}")


def _merge_wire_metadata(existing_meta: Any, extra_meta: dict[str, Any]) -> dict[str, Any]:
    """Copy caller metadata without mutating it, rejecting non-mapping ``metadata`` or ``_wire_extra``."""
    if existing_meta is None:
        merged_meta: dict[str, Any] = {}
    elif isinstance(existing_meta, Mapping):
        merged_meta = dict(existing_meta)
    else:
        raise ValueError("metadata must be a mapping")
    if extra_meta:
        prior_extra = merged_meta.get("_wire_extra")
        if prior_extra is None:
            merged_meta["_wire_extra"] = dict(extra_meta)
        elif isinstance(prior_extra, Mapping):
            merged_meta["_wire_extra"] = {**prior_extra, **extra_meta}
        else:
            raise ValueError("metadata._wire_extra must be a mapping")
    return merged_meta


def _to_finite_float(value: Any, *, field_name: str, default: float | None = None) -> float:
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"{field_name} must not be None")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not bool")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite")
    return val


class AgentToolProposal(_Model):
    """Structured financial tool call proposed by an autonomous AI agent (wire-compatible with ``guardkernel``)."""

    proposal_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    tool_name: str
    agent_id: str = "agent_default"
    agent_role: str = "ops_agent"
    session_id: str = "sess_default"
    user_id: str = "usr_default"
    tenant_id: str = "tenant_default"
    account_id: str | None = None
    order_id: str | None = None
    payee_id: str | None = None
    amount: float = Field(ge=0.0, le=MAX_AMOUNT, allow_inf_nan=False)
    currency: str = "USD"
    destination_account: str | None = None
    destination_corridor: str = "US"
    idempotency_key: str | None = None
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _plausible_ts(cls, v: datetime) -> datetime:
        return _check_time(v)

    @field_validator("currency")
    @classmethod
    def _upper_currency(cls, v: str) -> str:
        return v.strip().upper()

    @classmethod
    def from_wire(cls, data: Mapping[str, Any] | Any) -> AgentToolProposal:
        """Build from a raw wire dict or duck-typed proposal object, folding unrecognised fields into ``metadata``."""
        if isinstance(data, cls):
            return data
        raw = _to_plain_dict(data)
        known = set(cls.model_fields)
        base: dict[str, Any] = {}
        extra_meta: dict[str, Any] = {}
        for k, v in raw.items():
            if k in known:
                base[k] = v
            else:
                extra_meta[k] = v
        if "amount" in base:
            base["amount"] = _to_finite_float(base["amount"], field_name="amount")
        base["metadata"] = _merge_wire_metadata(base.get("metadata"), extra_meta)
        return cls.model_validate(base)


class AgentTelemetryContext(_Model):
    """Point-in-time account/order/payee telemetry accompanying an agent tool call."""

    snapshot_id: str | None = None
    captured_at: datetime | None = None
    account_id: str | None = None
    account_balance: float = Field(default=0.0, allow_inf_nan=False)
    credit_limit: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    order_amount: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    already_refunded: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    order_currency: str | None = None
    return_verified: bool = False
    payee_age_seconds: int | None = None
    account_ato_risk: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    payee_sanctioned: bool = False
    last_credit_escalation_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("captured_at", "last_credit_escalation_at")
    @classmethod
    def _plausible_opt_ts(cls, v: datetime | None) -> datetime | None:
        return v if v is None else _check_time(v)

    @classmethod
    def from_wire(cls, data: Mapping[str, Any] | Any) -> AgentTelemetryContext:
        """Build from a raw wire dict or duck-typed snapshot object, folding unrecognised fields into ``metadata``."""
        if isinstance(data, cls):
            return data
        raw = _to_plain_dict(data)
        known = set(cls.model_fields)
        base: dict[str, Any] = {}
        extra_meta: dict[str, Any] = {}
        for k, v in raw.items():
            if k in known:
                base[k] = v
            else:
                extra_meta[k] = v
        for num_field in ("account_balance", "credit_limit", "already_refunded", "account_ato_risk"):
            if num_field in base and base[num_field] is not None:
                base[num_field] = _to_finite_float(base[num_field], field_name=num_field)
        if base.get("order_amount") is not None:
            base["order_amount"] = _to_finite_float(base["order_amount"], field_name="order_amount")
        base["metadata"] = _merge_wire_metadata(base.get("metadata"), extra_meta)
        return cls.model_validate(base)


class AgentRiskResponse(_Model):
    """Typed risk-scoring response for an autonomous agent tool call (compatible with ``guardkernel`` clients)."""

    event_id: int
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    risk_score: str
    signals: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    reasons: list[ReasonCode] = Field(default_factory=list)
    recommended_action: _ActionName = "approve"
    model_version: str
    policy_version: str | None = None
    latency_us: float | None = None
    provider: str = "fraudkernel"
    metadata: dict[str, Any] = Field(default_factory=dict)


def proposal_to_event(
    proposal: AgentToolProposal | Mapping[str, Any] | Any,
    telemetry: AgentTelemetryContext | Mapping[str, Any] | Any | None = None,
    *,
    default_rail: Rail = "instant",
) -> Event:
    """Deterministically project an agent tool proposal and optional telemetry context onto a :class:`Event`."""
    prop = AgentToolProposal.from_wire(proposal)
    tel = None if telemetry is None else AgentTelemetryContext.from_wire(telemetry)

    event_type = TOOL_EVENT_TYPES.get(prop.tool_name, "payment")
    rail: Rail = TOOL_RAILS.get(prop.tool_name, default_rail)
    counterparty_raw = prop.payee_id or prop.destination_account or prop.order_id
    counterparty_type = (
        "payout_method"
        if prop.payee_id
        else ("merchant" if prop.order_id else ("external" if prop.destination_account else "none"))
    )
    ts = prop.timestamp if prop.timestamp.tzinfo is not None else prop.timestamp.replace(tzinfo=timezone.utc)
    extra: dict[str, float | int | str | None] = {
        "tool_name": prop.tool_name,
        "agent_role": prop.agent_role,
        "tenant_id": prop.tenant_id,
        "corridor": prop.destination_corridor.strip().upper(),
        "ato_risk": float(tel.account_ato_risk) if tel is not None else 0.0,
        "payee_age_s": float(tel.payee_age_seconds) if (tel is not None and tel.payee_age_seconds is not None) else -1.0,
    }
    return Event(
        event_id=deterministic_int_id("event", prop.proposal_id),
        event_time=ts.astimezone(timezone.utc),
        account_id=deterministic_int_id("account", prop.account_id or prop.user_id),
        device_id=deterministic_int_id("agent", prop.agent_id),
        ip_id=deterministic_int_id("session", prop.session_id),
        counterparty_id=deterministic_int_id("counterparty", counterparty_raw),
        counterparty_type=counterparty_type,
        event_type=event_type,
        rail=rail,
        amount=float(prop.amount),
        currency=prop.currency,
        channel="ai_agent",
        extra=extra,
    )
