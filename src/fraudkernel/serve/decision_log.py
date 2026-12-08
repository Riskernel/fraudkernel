"""Decision log: one plain JSON object per line, appended for every scored event. No hashes, no chaining."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..schema import Event, Score

__all__ = ["DecisionLog"]


class DecisionLog:
    """Append-only JSON lines. ``path=None`` makes every call a no-op. API keys never reach this class."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = None if path is None else Path(path)
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: Event, score: Score, *, flagged: bool, threshold: float, alert_id: int | None) -> None:
        """Append one decision."""
        if self.path is None:
            return
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event_id": event.event_id,
            "account_id": event.account_id,
            "amount": event.amount,
            "score": score.score,
            "decision": "flag" if flagged else "pass",
            "threshold": threshold,
            "alert_id": alert_id,
            "reason_codes": [r.code for r in score.reasons],
            "model_version": score.model_version,
            "policy_version": score.policy_version,
            "latency_us": score.latency_us,
        }
        line = json.dumps(rec, sort_keys=True, allow_nan=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)
