"""Alert store: one SQLite file, plain tables, safe to share between threads. No web framework in here."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ..schema import Event, Score

__all__ = ["AlertStore", "Label"]

Label = Literal["fraud", "legit"]
STATUSES = ("open", "fraud", "legit")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  event_time TEXT NOT NULL,
  account_id INTEGER NOT NULL,
  amount REAL NOT NULL,
  score REAL NOT NULL,
  model_version TEXT NOT NULL,
  reasons TEXT NOT NULL,
  event TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'fraud', 'legit')),
  labelled_at TEXT
);
CREATE INDEX IF NOT EXISTS alerts_status_score ON alerts (status, score DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["reasons"] = json.loads(d["reasons"])
    d["event"] = json.loads(d["event"])
    return d


class AlertStore:
    """Alerts raised by the service. One connection behind a lock; ``path`` may be ``":memory:"``."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(_SCHEMA)

    def add(self, score: Score, event: Event) -> int:
        """Store an alert for ``event``; a second alert for the same ``event_id`` returns the first one's id."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO alerts (event_id, created_at, event_time, account_id, amount,"
                " score, model_version, reasons, event)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.event_id,
                    _now(),
                    event.event_time.isoformat(),
                    event.account_id,
                    event.amount,
                    score.score,
                    score.model_version,
                    json.dumps([r.model_dump() for r in score.reasons]),
                    event.model_dump_json(),
                ),
            )
            self._db.commit()
            r = self._db.execute("SELECT id FROM alerts WHERE event_id = ?", (event.event_id,)).fetchone()
        return int(r["id"])

    def get(self, alert_id: int) -> dict[str, Any] | None:
        """One alert with its reasons and event decoded, or None."""
        with self._lock:
            r = self._db.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return None if r is None else _row(r)

    def list(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Alerts, highest score first (newest first on ties); ``status`` is open, fraud, legit or None for all."""
        if status is not None and status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES} or None")
        limit = max(1, min(int(limit), 500))
        where, args = ("", ()) if status is None else ("WHERE status = ?", (status,))
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM alerts {where} ORDER BY score DESC, id DESC LIMIT ? OFFSET ?",  # noqa: S608 (where is fixed text)
                (*args, limit, max(0, int(offset))),
            ).fetchall()
        return [_row(r) for r in rows]

    def label(self, alert_id: int, label: Label) -> dict[str, Any] | None:
        """Mark an alert fraud or legit; returns the updated alert, or None when it does not exist."""
        if label not in ("fraud", "legit"):
            raise ValueError("label must be 'fraud' or 'legit'")
        with self._lock:
            cur = self._db.execute("UPDATE alerts SET status = ?, labelled_at = ? WHERE id = ?", (label, _now(), alert_id))
            self._db.commit()
            if cur.rowcount == 0:
                return None
        return self.get(alert_id)

    def counts(self) -> dict[str, int]:
        """Alert counts by status (every status present, zero when empty)."""
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) AS n FROM alerts GROUP BY status").fetchall()
        out: dict[str, int] = dict.fromkeys(STATUSES, 0)
        out.update({r["status"]: int(r["n"]) for r in rows})
        return out

    def close(self) -> None:
        """Close the database."""
        with self._lock:
            self._db.close()
