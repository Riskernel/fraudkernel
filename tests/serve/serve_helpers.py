"""Shared helpers for the serve tests (imported by name: this folder is on sys.path under pytest's default import mode)."""

from __future__ import annotations

from typing import Any

import numpy as np

from fraudkernel.schema import Event, ReasonCode, Score

KEY = "test-key-0123456789-abcdef"  # gitleaks:allow


class ConstScorer:
    """A scorer with no model: every event gets the same score, so web tests need no fitted detector."""

    model_version = "const-1"

    def __init__(self, score: float = 0.9, threshold: float | None = 0.5, reasons: list[ReasonCode] | None = None) -> None:
        self._score = score
        self.suggested_threshold = threshold
        self._reasons = reasons or []
        self.seen: list[int] = []

    def score_event(self, event: Event) -> Score:
        self.seen.append(event.event_id)
        return Score(event_id=event.event_id, score=self._score, reasons=self._reasons, model_version=self.model_version)


def make_event(i: int = 1, **kw: Any) -> Event:
    base: dict[str, Any] = {
        "event_id": i,
        "event_time": "2026-01-01T10:00:00",
        "account_id": 5,
        "event_type": "payment",
        "rail": "card_cnp",
        "amount": 12.5,
    }
    base.update(kw)
    return Event.model_validate(base)


def payload(i: int = 1, **kw: Any) -> dict[str, Any]:
    return make_event(i, **kw).model_dump(mode="json")


def batch_scores(detector: Any, spec: Any, events: list[Event]) -> np.ndarray:
    """Scores the batch path gives a stream: the batch feature table over the whole stream, then the detector."""
    from fraudkernel.detectors import ScoreView
    from fraudkernel.features import batch_features
    from fraudkernel.schema.frames import events_to_frame

    frame = events_to_frame(events)
    if frame["event_time"].dt.tz is not None:
        frame["event_time"] = frame["event_time"].dt.tz_convert(None)
    frame["referrer_id"] = [e.extra.get("referrer_id") for e in events]
    X = batch_features(frame, spec)
    return np.asarray(detector.score(ScoreView(events=frame, X=X)), dtype="float64")
