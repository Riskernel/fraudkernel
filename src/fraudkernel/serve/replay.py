"""Replay a simulated world through the running HTTP service, one event per request.

The payloads carry only what a decision sees at the time: the event fields and the observable extras. Truth columns and the
label process never leave the simulator. ``httpx.Client`` is the only dependency (the `serve` extra); a Starlette
``TestClient`` works in its place, which is how the tests drive it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from ..columns import FEATURE_COLUMNS

__all__ = ["ReplayError", "ReplaySummary", "replay", "row_to_payload", "simulated_payloads", "wait_healthy"]

_TOP = (
    "event_id",
    "event_time",
    "account_id",
    "device_id",
    "ip_id",
    "counterparty_id",
    "counterparty_type",
    "event_type",
    "rail",
    "amount",
)
_INT = ("event_id", "account_id", "device_id", "ip_id", "counterparty_id")
_EXTRA = tuple(c for c in FEATURE_COLUMNS if c not in _TOP)  # category, geo_km, session_sec, referrer_id, legacy_score


class ReplayError(RuntimeError):
    """The service refused or failed a request in a way a retry will not fix."""


def _plain(v: Any) -> Any:
    """A JSON-safe Python value: numpy scalars unwrapped, NaN as None, times as ISO text."""
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def row_to_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    """One simulated row as the JSON body of ``POST /v1/score``. Only observable columns are read, whatever else the row holds."""
    out: dict[str, Any] = {}
    for c in _TOP:
        v = _plain(row[c])
        if c in _INT:
            v = -1 if v is None else int(v)
        elif c == "amount":
            v = 0.0 if v is None else float(v)
        out[c] = v
    out["extra"] = {c: _plain(row[c]) for c in _EXTRA}
    return out


def simulated_payloads(scenario: str, seed: int, n_events: int, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Payloads for a simulated world in time order (the observable view; at most ``limit`` of them)."""
    from .. import sim

    df = sim.make(scenario, seed=seed, n_events=n_events, view="observable")
    df = df.sort_values("event_time", kind="stable").reset_index(drop=True)
    cols = ["event_id", *FEATURE_COLUMNS]
    for i, row in enumerate(df[cols].to_dict("records")):
        if limit is not None and i >= limit:
            return
        yield row_to_payload(row)


@dataclass(frozen=True)
class ReplaySummary:
    """What a replay did."""

    sent: int
    rate_limited_retries: int
    max_score: float | None
    elapsed_s: float
    alerts: dict[str, int] | None = None
    score_p99_us: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for ``--json``."""
        return asdict(self)


def wait_healthy(
    client: Any,
    timeout_s: float = 60.0,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Poll ``/healthz`` until the service answers, or raise :class:`ReplayError` after ``timeout_s``."""
    deadline = clock() + timeout_s
    while True:
        try:
            if client.get("/healthz").status_code == 200:
                return
        except Exception:  # noqa: BLE001 - any connection trouble just means the service is not up yet
            pass
        if clock() >= deadline:
            raise ReplayError("the service did not become healthy in time")
        sleep(0.5)


def replay(
    client: Any,
    payloads: Iterable[Mapping[str, Any]],
    *,
    api_key: str,
    rate_per_second: float | None = None,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ReplaySummary:
    """Send each payload to ``/v1/score``, pacing to ``rate_per_second``.

    A 429 is waited out (up to ``max_retries`` times each).
    """
    headers = {"X-API-Key": api_key}
    start = clock()
    sent = retries = 0
    max_score: float | None = None
    for payload in payloads:
        if rate_per_second:
            due = start + sent / rate_per_second
            if (wait := due - clock()) > 0:
                sleep(wait)
        for attempt in range(max_retries + 1):
            resp = client.post("/v1/score", json=dict(payload), headers=headers)
            if resp.status_code != 429:
                break
            if attempt == max_retries:
                raise ReplayError("rate limited and out of retries")
            retries += 1
            sleep(float(resp.headers.get("retry-after", "1")))
        if resp.status_code == 409:
            raise ReplayError(
                f"event {payload.get('event_id')}: the service already scored this event id with different content "
                "(a replay into a service that already holds events; use a fresh database or other event ids)"
            )
        if resp.status_code != 200:
            raise ReplayError(f"event {payload.get('event_id')}: HTTP {resp.status_code}")
        s = float(resp.json()["score"])
        max_score = s if max_score is None else max(max_score, s)
        sent += 1
    alerts = p99 = None
    stats = client.get("/v1/stats", headers=headers)
    if stats.status_code == 200:
        body = stats.json()
        alerts, p99 = body.get("alerts"), body.get("score_latency", {}).get("p99_us")
    return ReplaySummary(sent, retries, max_score, clock() - start, alerts, p99)
