"""Streaming incremental ring tracker with proven batch parity against :func:`fraudkernel.graph.ring_features`.

Processes events one at a time in non-decreasing time order. Equal timestamps never see each other (matching the batch
engine), fraud labels arrive asynchronously via :meth:`IncrementalRingTracker.observe_label`, and hashed identity
attributes arrive via :meth:`IncrementalRingTracker.observe_attribute`.
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from ..schema import EntityAttribute
from ._core import NODE_TYPES, STRIDE
from .rings import (
    DEFAULT_LONG_WINDOW,
    DEFAULT_MAX_ENTITY_DEGREE,
    DEFAULT_SHORT_WINDOW,
    DEFAULT_TRAILING_WINDOW,
    RING_FEATURE_COLUMNS,
    ring_features,
)

__all__ = ["IncrementalRingTracker", "RingParityReport", "check_ring_parity"]

_CODE = {name: i for i, name in enumerate(NODE_TYPES)}
_OTHER = _CODE["other"]


def _seconds(value: Any) -> float:
    if pd.isna(value):
        return math.nan
    if isinstance(value, (datetime, np.datetime64, pd.Timestamp)):
        return float(pd.Timestamp(value).value) / 1e9
    return float(value)


def _get(event: Any, name: str, default: Any = None) -> Any:
    if isinstance(event, Mapping):
        return event.get(name, default)
    if hasattr(event, name):
        return getattr(event, name)
    extra = getattr(event, "extra", None)
    return extra.get(name, default) if isinstance(extra, Mapping) else default


def _int_id(value: Any) -> int:
    if value is None:
        return -1
    if isinstance(value, (int, np.integer)):
        v = int(value)
        return v if v >= 0 else -1
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return int(f) if math.isfinite(f) and f >= 0 else -1
    return -1


def _cp_key(cp_id: int, cp_type: Any) -> int:
    if cp_id < 0 or cp_type is None:
        return -1
    s = str(cp_type)
    if s == "none" or not s:
        return -1
    return _CODE.get(s, _OTHER) * STRIDE + cp_id


class _EntityWindow:
    """Trailing ``(t, account_id)`` window for one entity key."""

    __slots__ = ("events", "counts")

    def __init__(self) -> None:
        self.events: deque[tuple[float, int]] = deque()
        self.counts: Counter[int] = Counter()

    def add(self, t: float, acct: int, cutoff: float) -> None:
        self.events.append((t, acct))
        self.counts[acct] += 1
        self.trim(cutoff)

    def trim(self, cutoff: float) -> None:
        while self.events and self.events[0][0] < cutoff:
            _, a = self.events.popleft()
            self.counts[a] -= 1
            if self.counts[a] <= 0:
                del self.counts[a]

    def active_accounts(self, cutoff: float) -> set[int]:
        if not self.events or self.events[0][0] >= cutoff:
            return set(self.counts.keys())
        seen: set[int] = set()
        for ts, a in reversed(self.events):
            if ts < cutoff:
                break
            seen.add(a)
        return seen


class _TimeWindow:
    """Trailing event timestamps for velocity-burst ratios."""

    __slots__ = ("times",)

    def __init__(self) -> None:
        self.times: list[float] = []

    def add(self, t: float, cutoff: float) -> None:
        self.times.append(t)
        k = bisect_left(self.times, cutoff)
        if k >= 64:
            del self.times[:k]

    def count_since(self, cutoff: float) -> int:
        if not self.times:
            return 0
        return len(self.times) - bisect_left(self.times, cutoff)


class IncrementalRingTracker:
    """Stateful streaming tracker computing :data:`RING_FEATURE_COLUMNS` one event at a time.

    Guarantees exact parity with :func:`~fraudkernel.graph.ring_features` on any event stream replayed in time order
    with delayed labels arriving via :meth:`observe_label` and hashed identity attributes via :meth:`observe_attribute`.
    """

    def __init__(
        self,
        *,
        trailing_window: float = DEFAULT_TRAILING_WINDOW,
        short_window: float = DEFAULT_SHORT_WINDOW,
        long_window: float = DEFAULT_LONG_WINDOW,
        max_entity_degree: int = DEFAULT_MAX_ENTITY_DEGREE,
    ) -> None:
        if trailing_window <= 0 or short_window <= 0 or long_window <= 0:
            raise ValueError("windows must be positive")
        if max_entity_degree < 2:
            raise ValueError("max_entity_degree must be at least 2")
        self.trailing_window = float(trailing_window)
        self.short_window = float(short_window)
        self.long_window = float(long_window)
        self.max_entity_degree = int(max_entity_degree)
        self._max_vel_window = max(self.short_window, self.long_window)
        self._seen_acct_dev: dict[int, set[int]] = {}
        self._seen_acct_cp: dict[int, set[int]] = {}
        self._dev_win: dict[int, _EntityWindow] = {}
        self._ip_win: dict[int, _EntityWindow] = {}
        self._cp_win: dict[int, _EntityWindow] = {}
        self._acc_vel: dict[int, _TimeWindow] = {}
        self._cp_vel: dict[int, _TimeWindow] = {}
        self._fraud_labels: dict[int, list[float]] = {}
        self._event_acct: dict[int, int] = {}
        self._attr_accounts: dict[tuple[str, str], dict[int, float]] = {}
        self._attr_entries: dict[tuple[str, str], list[tuple[float, int]]] = {}
        self._account_attrs: dict[int, dict[tuple[str, str], float]] = {}
        self._pending: list[tuple[float, int, int, int, int]] = []
        self._latest = -math.inf

    @property
    def latest_time(self) -> float:
        """Latest event timestamp processed (``-inf`` before the first event)."""
        return self._latest

    def _commit_pending(self) -> None:
        for t, acc, dev_k, ip_k, cp_k in self._pending:
            trail_cut = t - self.trailing_window
            vel_cut = t - self._max_vel_window
            if acc >= 0:
                self._acc_vel.setdefault(acc, _TimeWindow()).add(t, vel_cut)
                if dev_k >= 0:
                    self._seen_acct_dev.setdefault(acc, set()).add(dev_k)
                    self._dev_win.setdefault(dev_k, _EntityWindow()).add(t, acc, trail_cut)
                if ip_k >= 0:
                    self._ip_win.setdefault(ip_k, _EntityWindow()).add(t, acc, trail_cut)
                if cp_k >= 0:
                    self._seen_acct_cp.setdefault(acc, set()).add(cp_k)
                    self._cp_win.setdefault(cp_k, _EntityWindow()).add(t, acc, trail_cut)
            if cp_k >= 0:
                self._cp_vel.setdefault(cp_k, _TimeWindow()).add(t, vel_cut)
        self._pending = []

    def observe_label(
        self,
        event_id: int | None,
        label: float | int | None,
        label_time: Any,
        *,
        account_id: int | None = None,
    ) -> None:
        """Record an arrived fraud label (only confirmed fraud ``label == 1`` affects 2-hop exposure)."""
        if label is None or float(label) != 1.0:
            return
        lt = _seconds(label_time)
        if not math.isfinite(lt):
            return
        acct = account_id if account_id is not None else (self._event_acct.get(int(event_id)) if event_id is not None else None)
        if acct is None or acct < 0:
            raise KeyError(f"event {event_id!r} was not seen by this tracker; pass account_id=")
        insort(self._fraud_labels.setdefault(int(acct), []), lt)

    def observe_attribute(self, attr: EntityAttribute) -> None:
        """Register one hashed identity attribute for an account (used only for events strictly after ``first_seen``)."""
        if attr.entity_type != "account" or attr.entity_id < 0:
            return
        sec = _seconds(attr.first_seen)
        if not math.isfinite(sec):
            return
        key = (attr.name, attr.value_hash)
        aid = int(attr.entity_id)
        amap = self._attr_accounts.setdefault(key, {})
        entries = self._attr_entries.setdefault(key, [])
        old = amap.get(aid)
        if old is None:
            amap[aid] = sec
            insort(entries, (sec, aid))
            self._account_attrs.setdefault(aid, {})[key] = sec
        elif sec < old:
            pos = bisect_left(entries, (old, aid))
            if pos < len(entries) and entries[pos] == (old, aid):
                del entries[pos]
            amap[aid] = sec
            insort(entries, (sec, aid))
            self._account_attrs.setdefault(aid, {})[key] = sec

    def _is_tainted(self, acct: int, t: float) -> bool:
        ls = self._fraud_labels.get(acct)
        if not ls:
            return False
        pos = bisect_left(ls, t)
        return pos > 0 and ls[pos - 1] >= t - self.trailing_window

    def _shared_attr_degree(self, acc: int, t: float) -> float:
        attr_map = self._account_attrs.get(acc)
        if not attr_map:
            return 0.0
        peers: set[int] = set()
        for key, first_self in attr_map.items():
            if first_self >= t:
                continue
            entries = self._attr_entries[key]
            cnt = bisect_left(entries, (t, -1))
            if cnt > self.max_entity_degree:
                continue
            for _, other in entries[:cnt]:
                if other != acc:
                    peers.add(other)
        return float(len(peers))

    def process(self, event: Any) -> dict[str, float]:
        """Compute ring features strictly before ``event`` and record it for subsequent events."""
        t = _seconds(_get(event, "event_time"))
        if not math.isfinite(t):
            raise ValueError("event_time is missing or non-finite")
        if t < self._latest:
            raise ValueError(f"event_time {t} is earlier than latest seen {self._latest}")
        if t > self._latest:
            self._commit_pending()
            self._latest = t

        acc = _int_id(_get(event, "account_id", -1))
        dev_id = _int_id(_get(event, "device_id", -1))
        ip_id = _int_id(_get(event, "ip_id", -1))
        cp_id = _int_id(_get(event, "counterparty_id", -1))
        cp_type = _get(event, "counterparty_type", "none")

        dev_k = _CODE["device"] * STRIDE + dev_id if dev_id >= 0 else -1
        ip_k = _CODE["ip"] * STRIDE + ip_id if ip_id >= 0 else -1
        cp_k = _cp_key(cp_id, cp_type)

        nan = math.nan
        trail_cut = t - self.trailing_window
        is_new_dev = nan if (acc < 0 or dev_k < 0) else (0.0 if dev_k in self._seen_acct_dev.get(acc, ()) else 1.0)
        is_new_cp = nan if (acc < 0 or cp_k < 0) else (0.0 if cp_k in self._seen_acct_cp.get(acc, ()) else 1.0)

        dev_active = self._dev_win[dev_k].active_accounts(trail_cut) if dev_k in self._dev_win else set()
        ip_active = self._ip_win[ip_k].active_accounts(trail_cut) if ip_k in self._ip_win else set()
        cp_active = self._cp_win[cp_k].active_accounts(trail_cut) if cp_k in self._cp_win else set()

        dev_other = nan if dev_k < 0 else float(len(dev_active) - (1 if acc in dev_active else 0))
        ip_other = nan if ip_k < 0 else float(len(ip_active) - (1 if acc in ip_active else 0))
        cp_other = nan if cp_k < 0 else float(len(cp_active) - (1 if acc in cp_active else 0))

        tainted_peers: set[int] = set()
        for k, active in ((dev_k, dev_active), (ip_k, ip_active), (cp_k, cp_active)):
            if k < 0 or len(active) > self.max_entity_degree:
                continue
            for peer in active:
                if peer != acc and peer not in tainted_peers and self._is_tainted(peer, t):
                    tainted_peers.add(peer)

        scale = self.short_window / self.long_window
        if acc >= 0:
            aw = self._acc_vel.get(acc)
            a_short = float(aw.count_since(t - self.short_window)) if aw else 0.0
            a_long = float(aw.count_since(t - self.long_window)) if aw else 0.0
            acc_burst = a_short / max(a_long * scale, 1.0)
        else:
            acc_burst = nan

        if cp_k >= 0:
            cw = self._cp_vel.get(cp_k)
            c_short = float(cw.count_since(t - self.short_window)) if cw else 0.0
            c_long = float(cw.count_since(t - self.long_window)) if cw else 0.0
            cp_burst = c_short / max(c_long * scale, 1.0)
        else:
            cp_burst = nan

        shared_attr = self._shared_attr_degree(acc, t) if acc >= 0 else 0.0

        self._pending.append((t, acc, dev_k, ip_k, cp_k))
        eid = _get(event, "event_id", None)
        if eid is not None and acc >= 0:
            self._event_acct[int(eid)] = acc

        return {
            "is_new_device_for_account": is_new_dev,
            "is_new_counterparty_for_account": is_new_cp,
            "device_ring_accounts": dev_other,
            "ip_ring_accounts": ip_other,
            "counterparty_ring_accounts": cp_other,
            "ring_2hop_known_fraud": float(len(tainted_peers)),
            "account_burst_ratio": acc_burst,
            "counterparty_fan_in_burst_ratio": cp_burst,
            "ring_shared_attr_degree": shared_attr,
        }


@dataclass(frozen=True)
class RingParityReport:
    """Comparison of batch :func:`ring_features` against streaming :class:`IncrementalRingTracker`."""

    equal: bool
    n_rows: int
    n_columns: int
    max_abs_diff: float
    mismatches: dict[str, float]


def check_ring_parity(
    events: pd.DataFrame,
    *,
    label_stream: pd.DataFrame | None = None,
    attributes: Iterable[EntityAttribute] | None = None,
    trailing_window: float = DEFAULT_TRAILING_WINDOW,
    short_window: float = DEFAULT_SHORT_WINDOW,
    long_window: float = DEFAULT_LONG_WINDOW,
    max_entity_degree: int = DEFAULT_MAX_ENTITY_DEGREE,
    atol: float = 1e-12,
) -> RingParityReport:
    """Replay ``events`` through :class:`IncrementalRingTracker` and compare cell-by-cell with :func:`ring_features`."""
    attrs = list(attributes) if attributes is not None else None
    batch = ring_features(
        events,
        label_stream=label_stream,
        attributes=attrs,
        trailing_window=trailing_window,
        short_window=short_window,
        long_window=long_window,
        max_entity_degree=max_entity_degree,
    )
    tracker = IncrementalRingTracker(
        trailing_window=trailing_window,
        short_window=short_window,
        long_window=long_window,
        max_entity_degree=max_entity_degree,
    )
    if attrs:
        for attr in attrs:
            tracker.observe_attribute(attr)

    # Pre-schedule fraud labels by arrival time so observe_label fires strictly before later events.
    label_queue: list[tuple[float, int, int]] = []
    if label_stream is not None and len(label_stream):
        lbl_col = "label" if "label" in label_stream.columns else "observed_label"
        pos = label_stream.loc[(pd.to_numeric(label_stream[lbl_col], errors="coerce") == 1) & label_stream["label_time"].notna()]
        ev_map = events.set_index("event_id")["account_id"] if "event_id" in events.columns else None
        for _, row in pos.iterrows():
            lt = _seconds(row["label_time"])
            if not math.isfinite(lt):
                continue
            eid = int(row["event_id"]) if "event_id" in pos.columns and pd.notna(row["event_id"]) else -1
            if "account_id" in pos.columns and pd.notna(row["account_id"]):
                aid = int(row["account_id"])
            elif ev_map is not None and eid in ev_map.index:
                aid = int(ev_map.loc[eid])
            else:
                continue
            label_queue.append((lt, eid, aid))
    elif "observed_label" in events.columns and "label_time" in events.columns:
        obs = pd.to_numeric(events["observed_label"], errors="coerce")
        pos = events.loc[(obs == 1) & events["label_time"].notna()]
        for _, row in pos.iterrows():
            lt = _seconds(row["label_time"])
            if math.isfinite(lt):
                eid = int(row["event_id"]) if "event_id" in pos.columns else -1
                label_queue.append((lt, eid, int(row["account_id"])))
    label_queue.sort(key=lambda x: x[0])

    t_sec = np.array([_seconds(v) for v in events["event_time"]], dtype="float64")
    order = np.argsort(t_sec, kind="stable")
    records = events.iloc[order].to_dict("records")
    li = 0
    rows_out: list[dict[str, float]] = []
    for pos_idx, rec in zip(order.tolist(), records, strict=True):
        et = float(t_sec[pos_idx])
        while li < len(label_queue) and label_queue[li][0] < et:
            lt, eid, aid = label_queue[li]
            tracker.observe_label(eid, 1, lt, account_id=aid)
            li += 1
        rows_out.append(tracker.process(rec))

    stream_df = pd.DataFrame(rows_out, index=events.index[order], columns=list(RING_FEATURE_COLUMNS)).reindex(events.index)
    mismatches: dict[str, float] = {}
    worst = 0.0
    for col in RING_FEATURE_COLUMNS:
        a = batch[col].to_numpy("float64")
        b = stream_df[col].to_numpy("float64")
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        if not np.array_equal(nan_a, nan_b):
            mismatches[col] = float("inf")
            worst = float("inf")
            continue
        both = ~nan_a
        diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        worst = max(worst, diff)
        if diff > atol:
            mismatches[col] = diff
    return RingParityReport(
        equal=not mismatches,
        n_rows=len(events),
        n_columns=len(RING_FEATURE_COLUMNS),
        max_abs_diff=worst,
        mismatches=mismatches,
    )
