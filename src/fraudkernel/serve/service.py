"""The decision service: score, apply the alert threshold, store the alert, write the log line, track latency.

No web framework in here, so the HTTP app and the agent tools share one code path.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ..eval.conformal import ConformalRiskController
from ..policy import PolicyBundle
from ..schema import (
    AgentRiskResponse,
    AgentTelemetryContext,
    AgentToolProposal,
    Event,
    Score,
    proposal_to_event,
)
from ..schema.models import Rail
from .bridge import score_to_agent_response
from .decision_log import DecisionLog
from .limits import LatencyWindow
from .scoring import Scorer
from .store import AlertStore, Label

__all__ = ["DecisionService", "EventIdConflict"]

_SEEN_EVENT_IDS = 100_000
_REPLAY_GAP_S = 300.0


class EventIdConflict(ValueError):
    """An event id was sent again with different content."""


def _iso_to_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


class DecisionService:
    """Scores events one at a time (a lock keeps the scorer's history consistent) and records what it decided.

    An event id seen before with the same content is a client retry: it gets the first score back and changes nothing. The same id
    with different content raises :class:`EventIdConflict`. The last 100,000 ids are remembered (in memory, like the history).
    """

    def __init__(
        self,
        scorer: Scorer,
        *,
        store: AlertStore | None = None,
        decision_log: DecisionLog | None = None,
        alert_threshold: float | None = None,
        policy: PolicyBundle | None = None,
        conformal: ConformalRiskController | None = None,
    ) -> None:
        self.scorer = scorer
        self.store = store if store is not None else AlertStore()
        self.log = decision_log if decision_log is not None else DecisionLog()
        self.policy = policy
        self.conformal = conformal
        if alert_threshold is None:
            if scorer.suggested_threshold is not None:
                alert_threshold = scorer.suggested_threshold
            elif policy is not None and policy.decisions:
                non_approve = [float(r.min_score) for r in policy.decisions if r.action != "approve"]
                alert_threshold = min(non_approve) if non_approve else 0.5
            else:
                alert_threshold = 0.5
        self.threshold = float(alert_threshold)
        self.score_latency = LatencyWindow()
        self.total_latency = LatencyWindow()
        self._lock = threading.Lock()
        self._scored = 0
        self._duplicates = 0
        self._labels_fed_back = 0
        self._fed_event_ids: set[int] = set()
        self._seen: OrderedDict[int, tuple[str, Score]] = OrderedDict()

    def score(self, event: Event) -> Score:
        """Score ``event``, raise an alert when the score reaches the threshold, and log the decision."""
        t0 = time.perf_counter()
        digest = hashlib.sha256(event.model_dump_json().encode("utf-8")).hexdigest()
        with self._lock:
            prior = self._seen.get(event.event_id)
            if prior is not None:
                if prior[0] != digest:
                    raise EventIdConflict(f"event_id {event.event_id} was already scored with different content")
                self._duplicates += 1
                self._seen.move_to_end(event.event_id)
                return prior[1]
            t1 = time.perf_counter()
            result = self.scorer.score_event(event)
            score_us = (time.perf_counter() - t1) * 1e6
            result = result.model_copy(update={"latency_us": score_us})
            flagged = result.score >= self.threshold
            alert_id = self.store.add(result, event) if flagged else None
            self.log.write(event, result, flagged=flagged, threshold=self.threshold, alert_id=alert_id)
            self._scored += 1
            self._seen[event.event_id] = (digest, result)
            if len(self._seen) > _SEEN_EVENT_IDS:
                self._seen.popitem(last=False)
        self.score_latency.add(score_us)
        self.total_latency.add((time.perf_counter() - t0) * 1e6)
        return result

    def score_agent_proposal(
        self,
        proposal: AgentToolProposal | Mapping[str, Any] | Any,
        telemetry: AgentTelemetryContext | Mapping[str, Any] | Any | None = None,
        *,
        default_rail: Rail = "instant",
    ) -> AgentRiskResponse:
        """Project an agent tool proposal onto an :class:`Event`, score it, and return :class:`AgentRiskResponse`."""
        event = proposal_to_event(proposal, telemetry, default_rail=default_rail)
        tel = None if telemetry is None else AgentTelemetryContext.from_wire(telemetry)
        result = self.score(event)
        eff_policy = self.policy if self.policy is not None else getattr(self.scorer, "policy", None)
        return score_to_agent_response(
            result,
            policy=eff_policy,
            conformal=self.conformal,
            group=event.rail,
            alert_threshold=self.threshold,
            telemetry=tel,
        )

    def label_alert(
        self,
        alert_id: int,
        label: Label,
        *,
        label_time: Any | None = None,
    ) -> dict[str, Any] | None:
        """Record an analyst verdict on ``alert_id`` and feed confirmed fraud verdicts into the feature engine."""
        updated = self.store.label(alert_id, label)
        if updated is None:
            return None
        if label == "fraud":
            provider = getattr(self.scorer, "provider", None)
            observe = getattr(provider, "observe_label", None)
            if callable(observe):
                eid = int(updated["event_id"])
                with self._lock:
                    if eid not in self._fed_event_ids:
                        effective_time = self._resolve_label_time(label_time, updated.get("labelled_at"), provider)
                        if bool(observe(eid, label, effective_time, event=updated.get("event"))):
                            self._fed_event_ids.add(eid)
                            self._labels_fed_back += 1
        return updated

    @staticmethod
    def _resolve_label_time(explicit: Any | None, labelled_at: Any | None, provider: Any) -> Any:
        if explicit is not None:
            return explicit
        wall_ts = _iso_to_seconds(labelled_at)
        engine = getattr(provider, "engine", None)
        clock = getattr(engine, "latest_time", None)
        if isinstance(clock, (int, float)) and math.isfinite(clock) and wall_ts is not None and wall_ts - clock > _REPLAY_GAP_S:
            return float(clock)
        return labelled_at if labelled_at is not None else datetime.now(timezone.utc).isoformat(timespec="seconds")

    def stats(self) -> dict[str, Any]:
        """Counts and latency percentiles for the status endpoint and the screen."""
        eff_policy = self.policy if self.policy is not None else getattr(self.scorer, "policy", None)
        return {
            "scored": self._scored,
            "duplicates": self._duplicates,
            "clamped": int(getattr(getattr(self.scorer, "provider", None), "n_clamped", 0)),
            "labels_fed_back": self._labels_fed_back,
            "alerts": self.store.counts(),
            "threshold": self.threshold,
            "model_version": self.scorer.model_version,
            "policy_version": eff_policy.version if eff_policy is not None else getattr(self.scorer, "policy_version", None),
            "score_latency": self.score_latency.summary(),
            "total_latency": self.total_latency.summary(),
        }
