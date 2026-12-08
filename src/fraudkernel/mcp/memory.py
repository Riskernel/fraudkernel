"""An in-process stand-in for the scoring API: a deterministic toy scorer with an alert queue.

It exists so the MCP tools can be tested and demoed with no server, no database and no model. It is not a detector: the score
is a fixed formula of the amount and two context fields, there to give reason codes and alerts something to carry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from ..schema import Event
from .client import ServeError

__all__ = ["InMemoryServe"]

LABELS = ("fraud", "legit")
STATUSES = ("open", "labeled", "all")


class InMemoryServe:
    """Scores events with a toy formula, queues an alert when the score reaches `alert_threshold`, and takes labels."""

    model_version = "demo-0"

    def __init__(self, alert_threshold: float = 0.6) -> None:
        self.alert_threshold = alert_threshold
        self._events: list[dict[str, Any]] = []
        self._alerts: dict[str, dict[str, Any]] = {}
        self._by_event: dict[int, str] = {}

    def score_event(self, event: Mapping[str, Any], *, detector: str | None = None) -> dict[str, Any]:
        try:
            ev = Event.model_validate(dict(event))
        except ValidationError as exc:
            raise ServeError(422, f"not a valid event: {exc.errors()[0]['loc']}: {exc.errors()[0]['msg']}") from exc
        if detector not in (None, "demo"):
            raise ServeError(404, f"unknown detector {detector!r}; this demo backend has only 'demo'")
        row = ev.model_dump(mode="json")
        score, reasons = self._score(ev)
        alert_id: str | None = self._by_event.get(ev.event_id)
        if alert_id is None:
            self._events.append(row)
            if score >= self.alert_threshold:
                alert_id = str(len(self._alerts) + 1)
                self._by_event[ev.event_id] = alert_id
                self._alerts[alert_id] = {
                    "alert_id": alert_id,
                    "event_id": ev.event_id,
                    "account_id": ev.account_id,
                    "score": score,
                    "status": "open",
                    "label": None,
                    "note": "",
                    "reasons": reasons,
                }
        return {
            "event_id": ev.event_id,
            "score": score,
            "reasons": reasons,
            "model_version": self.model_version,
            "policy_version": None,
            "alert_id": alert_id,
        }

    def list_alerts(self, *, status: str = "open", limit: int = 20, min_score: float | None = None) -> dict[str, Any]:
        if status not in STATUSES:
            raise ServeError(422, f"status must be one of {list(STATUSES)}, got {status!r}")
        rows = [a for a in self._alerts.values() if status == "all" or a["status"] == status]
        if min_score is not None:
            rows = [a for a in rows if a["score"] >= min_score]
        rows.sort(key=lambda a: (-a["score"], a["alert_id"]))
        out = [_summary(a) for a in rows[: max(0, limit)]]
        return {"alerts": out, "count": len(out)}

    def get_alert(self, alert_id: str) -> dict[str, Any]:
        a = self._alerts.get(alert_id)
        if a is None:
            raise ServeError(404, f"no alert {alert_id!r}")
        evidence = [r for r in self._events if r["account_id"] == a["account_id"]][-20:]
        return {**_summary(a), "reasons": a["reasons"], "evidence": evidence}

    def label_alert(self, alert_id: str, label: str, note: str = "") -> dict[str, Any]:
        if label not in LABELS:
            raise ServeError(422, f"label must be one of {list(LABELS)}, got {label!r}")
        a = self._alerts.get(alert_id)
        if a is None:
            raise ServeError(404, f"no alert {alert_id!r}")
        a.update(status="labeled", label=label, note=note)
        return _summary(a)

    @staticmethod
    def _score(ev: Event) -> tuple[float, list[dict[str, Any]]]:
        amount_part = ev.amount / (ev.amount + 500.0)
        no_device = 0.15 if ev.device_id == -1 else 0.0
        new_party = 0.1 if ev.counterparty_type not in ("none", "") and ev.counterparty_id == -1 else 0.0
        score = round(min(0.99, amount_part + no_device + new_party), 6)
        parts = [
            ("AMOUNT_HIGH", "amount", amount_part, f"amount {ev.amount:g} is large relative to a 500 scale"),
            ("DEVICE_UNKNOWN", "device_id", no_device, "no device recorded for the event"),
            ("COUNTERPARTY_UNKNOWN", "counterparty_id", new_party, "a counterparty type with no counterparty id"),
        ]
        reasons = [
            {"code": c, "feature": f, "contribution": round(v, 6), "description": d}
            for c, f, v, d in sorted(parts, key=lambda p: -p[2])
            if v > 0 and not math.isclose(v, 0.0)
        ]
        return score, reasons[:3]


def _summary(a: dict[str, Any]) -> dict[str, Any]:
    return {k: a[k] for k in ("alert_id", "event_id", "account_id", "score", "status", "label", "note")}
