"""In-process and HTTP risk-scoring bridge for autonomous financial agents (e.g. ``guardkernel``).

Zero dependency on external agent-guardrail libraries: :class:`FraudKernelRiskBridge` accepts either
:class:`~fraudkernel.schema.AgentToolProposal` / :class:`~fraudkernel.schema.AgentTelemetryContext` instances or plain
wire dicts / duck-typed models, maps them deterministically onto :class:`~fraudkernel.schema.Event`, scores them through
any :class:`~fraudkernel.serve.Scorer`, and returns both typed :class:`~fraudkernel.schema.AgentRiskResponse` payloads
and duck-typed :class:`BridgeAssessment` objects carrying exact :class:`decimal.Decimal` risk scores.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from ..eval.conformal import ConformalRiskController
from ..policy import PolicyBundle
from ..schema import (
    AgentRiskResponse,
    AgentTelemetryContext,
    AgentToolProposal,
    ReasonCode,
    Score,
    proposal_to_event,
)
from ..schema.models import Rail
from .scoring import Scorer

__all__ = ["BridgeAssessment", "FraudKernelRiskBridge", "score_to_agent_response"]

ActionName = Literal["approve", "step_up", "review", "decline"]


@dataclass(frozen=True)
class BridgeAssessment:
    """Normalized ``Decimal`` risk assessment duck-typing ``guardkernel``'s ``RiskAssessment`` interface."""

    score: Decimal
    signals: list[str] = field(default_factory=list)
    provider: str = "fraudkernel"
    metadata: dict[str, Any] = field(default_factory=dict)
    reasons: tuple[ReasonCode, ...] = ()
    recommended_action: ActionName = "approve"
    model_version: str = ""
    policy_version: str | None = None
    event_id: int = 0
    latency_us: float | None = None

    def to_response(self) -> AgentRiskResponse:
        """Convert this assessment back to the wire-serializable :class:`AgentRiskResponse` contract."""
        bounded = float(min(Decimal("1.0000"), max(Decimal("0.0000"), self.score)))
        reason_codes = [r.code for r in self.reasons]
        return AgentRiskResponse(
            event_id=self.event_id,
            score=bounded,
            risk_score=f"{bounded:.4f}",
            signals=list(self.signals),
            reason_codes=reason_codes,
            reasons=list(self.reasons),
            recommended_action=self.recommended_action,
            model_version=self.model_version or self.provider,
            policy_version=self.policy_version,
            latency_us=self.latency_us,
            provider=self.provider,
            metadata=dict(self.metadata),
        )


def _resolve_action(
    raw_score: float,
    *,
    policy: PolicyBundle | None,
    conformal: ConformalRiskController | None,
    group: str | None,
    alert_threshold: float | None,
) -> tuple[ActionName, float | None]:
    if conformal is not None:
        groups = [group] if group is not None else None
        p_legit = float(conformal.p_legit([raw_score], groups=groups)[0])
        action = str(conformal.triage([raw_score], groups=groups)[0])
        if action in ("approve", "step_up", "review", "decline"):
            return action, p_legit  # type: ignore[return-value]
    if policy is not None:
        return policy.decide(raw_score).action, None
    threshold = 0.5 if alert_threshold is None else float(alert_threshold)
    return ("review" if raw_score >= threshold else "approve"), None


def score_to_agent_response(
    score_obj: Score,
    *,
    policy: PolicyBundle | None = None,
    conformal: ConformalRiskController | None = None,
    group: str | None = None,
    alert_threshold: float | None = None,
    provider_name: str = "fraudkernel",
    telemetry: AgentTelemetryContext | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> AgentRiskResponse:
    """Turn a :class:`Score` into an :class:`AgentRiskResponse` with recommended action and explainable signals."""
    raw = float(score_obj.score)
    bounded = float(min(1.0, max(0.0, raw)))
    action, p_legit = _resolve_action(raw, policy=policy, conformal=conformal, group=group, alert_threshold=alert_threshold)
    reason_codes = [r.code for r in score_obj.reasons]
    signals: list[str] = []
    for code in reason_codes:
        if code not in signals:
            signals.append(code)
    if conformal is not None and action != "approve":
        sig = f"CONFORMAL_{action.upper()}"
        if sig not in signals:
            signals.append(sig)
    if telemetry is not None:
        if telemetry.account_ato_risk >= 0.70 and "HIGH_ACCOUNT_ATO_RISK" not in signals:
            signals.append("HIGH_ACCOUNT_ATO_RISK")
        if telemetry.payee_sanctioned and "SANCTIONED_PAYEE_SIGNAL" not in signals:
            signals.append("SANCTIONED_PAYEE_SIGNAL")
    meta: dict[str, Any] = {"recommended_action": action}
    if p_legit is not None:
        meta["conformal_p_legit"] = round(p_legit, 6)
    if bounded != raw:
        meta["raw_score"] = raw
    if extra_metadata:
        meta.update(extra_metadata)
    policy_version = score_obj.policy_version or (policy.version if policy is not None else None)
    return AgentRiskResponse(
        event_id=score_obj.event_id,
        score=bounded,
        risk_score=f"{bounded:.4f}",
        signals=signals,
        reason_codes=reason_codes,
        reasons=list(score_obj.reasons),
        recommended_action=action,
        model_version=score_obj.model_version,
        policy_version=policy_version,
        latency_us=score_obj.latency_us,
        provider=provider_name,
        metadata=meta,
    )


class FraudKernelRiskBridge:
    """In-process adapter exposing a :class:`Scorer` as both a typed agent risk API and a ``RiskSignalProvider``.

    Works directly with ``guardkernel``'s ``FraudKernelLocalProvider`` (via :meth:`score_proposal`) or directly as a
    ``RiskSignalProvider`` passed to ``FinancialRiskKernel`` (via :meth:`score`), with zero hard cross-package import.
    """

    def __init__(
        self,
        scorer: Scorer,
        *,
        policy: PolicyBundle | None = None,
        conformal: ConformalRiskController | None = None,
        alert_threshold: float | None = None,
        default_rail: Rail = "instant",
        provider_name: str = "fraudkernel",
    ) -> None:
        self.scorer = scorer
        self.policy = policy
        self.conformal = conformal
        self.alert_threshold = alert_threshold
        self.default_rail: Rail = default_rail
        self.provider_name = provider_name

    def _effective_policy(self, policy: Any) -> PolicyBundle | None:
        if isinstance(policy, PolicyBundle):
            return policy
        return self.policy if self.policy is not None else getattr(self.scorer, "policy", None)

    def score_proposal(
        self,
        proposal: AgentToolProposal | Mapping[str, Any] | Any,
        telemetry: AgentTelemetryContext | Mapping[str, Any] | Any | None = None,
        policy: PolicyBundle | Any | None = None,
    ) -> AgentRiskResponse:
        """Project ``proposal`` and ``telemetry`` onto an :class:`Event` and return an :class:`AgentRiskResponse`."""
        event = proposal_to_event(proposal, telemetry, default_rail=self.default_rail)
        tel = None if telemetry is None else AgentTelemetryContext.from_wire(telemetry)
        t0 = time.perf_counter()
        result = self.scorer.score_event(event)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        if result.latency_us is None:
            result = result.model_copy(update={"latency_us": elapsed_us})
        threshold = self.alert_threshold if self.alert_threshold is not None else self.scorer.suggested_threshold
        return score_to_agent_response(
            result,
            policy=self._effective_policy(policy),
            conformal=self.conformal,
            group=event.rail,
            alert_threshold=threshold,
            provider_name=self.provider_name,
            telemetry=tel,
        )

    def score(
        self,
        proposal: AgentToolProposal | Mapping[str, Any] | Any,
        snapshot: AgentTelemetryContext | Mapping[str, Any] | Any | None = None,
        policy: PolicyBundle | Any | None = None,
    ) -> BridgeAssessment:
        """Duck-typed ``RiskSignalProvider.score`` returning a :class:`BridgeAssessment` with exact ``Decimal`` score."""
        resp = self.score_proposal(proposal, telemetry=snapshot, policy=policy)
        meta: dict[str, Any] = {
            **resp.metadata,
            "event_id": resp.event_id,
            "model_version": resp.model_version,
            "policy_version": resp.policy_version,
            "reason_codes": list(resp.reason_codes),
            "recommended_action": resp.recommended_action,
            "latency_us": resp.latency_us,
        }
        return BridgeAssessment(
            score=Decimal(resp.risk_score),
            signals=list(resp.signals),
            provider=resp.provider,
            metadata=meta,
            reasons=tuple(resp.reasons),
            recommended_action=resp.recommended_action,
            model_version=resp.model_version,
            policy_version=resp.policy_version,
            event_id=resp.event_id,
            latency_us=resp.latency_us,
        )
