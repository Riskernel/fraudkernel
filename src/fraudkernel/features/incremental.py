"""The incremental feature engine: the same features as the batch engine, one event at a time.

Live scoring cannot rebuild a table per request. This engine keeps a small state per entity and returns, for each event,
the columns of a :class:`FeatureSpec` computed from events strictly earlier than it and from fraud labels that arrived
strictly earlier than it, the same rule the batch engine follows. Events must arrive in non-decreasing time order;
events with equal times do not see one another (as in the batch engine). Labels arrive separately, through
:meth:`IncrementalFeatureEngine.observe_label`.

State grows with the number of distinct entities ever seen, and an idle entity is never evicted: its all-time totals feed
`amt_ratio`, so dropping them would change features. Per entity the engine keeps the trailing windows plus those totals; a
window is trimmed only when that entity's next event arrives (an idle entity keeps its last windows until then). Pair tables
exist per ordered pair of entity types. When the spec uses labels it also keeps one small record per event (so a label can find
the event's entities) and the fraud labels of the last 30 days; without labels it keeps neither. Memory per entity is not
measured; size a long-running service by the number of distinct ids it will see.

Ties. Events with exactly equal times do not see one another (a feature counts only events strictly earlier), as in the batch
engine, however many there are: by default there is no cap, so `process_frame`, `replay_features` and `check_parity` equal
the batch table on any frame. A long-running service can bound memory with `max_pending=N`: the event that brings the
pending count to N commits them, so beyond N events at a single instant the later ones see the earlier ones (a documented
departure from batch, chosen by the caller).
"""

from __future__ import annotations

import copy
import math
from bisect import bisect_left, insort
from collections import Counter, deque
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .pit import KNOWN_FRAUD_WINDOW, TRAILING_WINDOW
from .schema import DEFAULT_SCHEMA, Schema
from .spec import FeatureSpec

__all__ = ["IncrementalFeatureEngine", "OutOfOrderError"]

_SWEEP_EVERY = 4096  # sweep expired fraud labels every this many events
_PRUNE_MIN = 64  # trim an entity's history only when at least this many events fell out of every window


class OutOfOrderError(ValueError):
    """An event arrived with a time earlier than one already seen."""


def _seconds(value: Any) -> float:
    """Event time as float seconds, the way :func:`fraudkernel.features.to_seconds` reads a column."""
    if isinstance(value, (datetime, np.datetime64, pd.Timestamp)):
        return float(pd.Timestamp(value).value) / 1e9
    return float(value)


def _get(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    if hasattr(event, name):
        return getattr(event, name)
    extra = getattr(event, "extra", None)
    return extra.get(name) if isinstance(extra, Mapping) else None


def _key(value: Any) -> Any:
    """The entity key of a raw id, or None when there is no such entity (missing, NaN or a negative id).

    An integer id stays an exact integer (no float64 round trip, so ids beyond 2**53 do not merge).
    """
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        v = int(value)
        return None if v < 0 else v
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f) or f < 0:
            return None
        return int(f) if f == int(f) else f
    if isinstance(value, str):
        return value
    return None if pd.isna(value) else value


class _History:
    """One entity's trailing events: times, running amount totals and all-time totals."""

    __slots__ = ("base", "cum", "last_t", "n_all", "sum_all", "t")

    def __init__(self) -> None:
        self.t: list[float] = []
        self.cum: list[float] = []  # cum[i] = amount total up to and including event i, since the entity's first event
        self.base = 0.0  # amount total before t[0]
        self.n_all = 0
        self.sum_all = 0.0
        self.last_t = math.nan

    def add(self, t: float, amount: float, cutoff: float) -> None:
        self.sum_all += amount
        self.t.append(t)
        self.cum.append(self.sum_all)
        self.n_all += 1
        self.last_t = t
        k = bisect_left(self.t, cutoff)
        if k >= _PRUNE_MIN:
            self.base = self.cum[k - 1]
            del self.t[:k]
            del self.cum[:k]

    def before(self, i: int) -> float:
        return self.base if i == 0 else self.cum[i - 1]


class _Pairs:
    """Distinct partner ids seen with one entity in the trailing window (a deque of events and a counter)."""

    __slots__ = ("events", "counts")

    def __init__(self) -> None:
        self.events: deque[tuple[float, Any]] = deque()
        self.counts: Counter[Any] = Counter()

    def trim(self, cutoff: float) -> None:
        while self.events and self.events[0][0] < cutoff:
            _, o = self.events.popleft()
            self.counts[o] -= 1
            if self.counts[o] <= 0:
                del self.counts[o]

    def distinct_since(self, cutoff: float) -> int:
        """Distinct partner ids among events at or after ``cutoff``, without changing the state."""
        if not self.events or self.events[0][0] >= cutoff:
            return len(self.counts)
        seen: set[Any] = set()
        for t, o in reversed(self.events):
            if t < cutoff:
                break
            seen.add(o)
        return len(seen)


class IncrementalFeatureEngine:
    """Features for one event at a time, equal to :func:`~fraudkernel.features.batch_features` on the same stream.

    ``process(event)`` returns the feature dict and records the event; ``peek(event)`` returns the same dict and changes
    nothing (not the clock, not the pairs, not the labels). A peek later than events still pending at the latest time works on
    a copy of the engine that has them committed, so it costs a copy of the state; use ``process`` on the hot path. Both take
    ``at=``, the time to process the event at (a service that clamps a late event passes the engine clock), and
    ``see_pending=True``, which makes the events waiting at the latest time visible to this one (a clamped event sees every
    earlier arrival, ties at the clock included). ``event`` is a
    mapping or an object with the column names as keys or attributes (a :class:`fraudkernel.schema.Event` works; an id that
    is not a field is read from ``extra``). Fraud labels are fed with ``observe_label`` when they arrive.

    ``max_pending=None`` (the default) keeps every event at the latest instant unseen until the clock moves, which is what
    makes the engine equal to the batch table on any frame. A service that must bound memory passes an integer (see the module
    doc for what that changes).
    """

    def __init__(self, spec: FeatureSpec, *, schema: Schema = DEFAULT_SCHEMA, max_pending: int | None = None) -> None:
        if max_pending is not None and max_pending < 1:
            raise ValueError("max_pending must be at least 1 (or None for no cap)")
        self.spec = spec
        self.max_pending = max_pending  # None: no cap, equal to batch on any ties; N: commit when N events wait at one instant
        self.schema = schema
        self.columns: list[str] = spec.columns
        self._max_window = max(*spec.windows.values(), TRAILING_WINDOW, KNOWN_FRAUD_WINDOW) if spec.windows else TRAILING_WINDOW
        self._hist: dict[str, dict[Any, _History]] = {e: {} for e in spec.entities}
        self._pairs: dict[tuple[str, str], dict[Any, _Pairs]] = {
            (e, o): {} for e in spec.entities for o in spec.entities if e != o and spec.pair_features
        }
        self._fraud_labels: dict[str, dict[Any, list[float]]] = {e: {} for e in spec.entities}
        self._event_keys: dict[Any, dict[str, Any]] = {}  # only when spec.use_labels: a label finds the event's entities here
        self._pending: list[tuple[float, float, dict[str, Any]]] = []  # events at the latest time: not yet visible
        self._latest = -math.inf
        self.n_events = 0

    # -- state updates ---------------------------------------------------------------------------------------------------

    def _commit_pending(self) -> None:
        for t, amount, keys in self._pending:
            cutoff = t - self._max_window
            for e, k in keys.items():
                if k is None:
                    continue
                self._hist[e].setdefault(k, _History()).add(t, amount, cutoff)
            for (e, o), table in self._pairs.items():
                ke, ko = keys[e], keys[o]
                if ke is None:
                    continue
                state = table.setdefault(ke, _Pairs())
                if ko is not None:
                    state.events.append((t, ko))
                    state.counts[ko] += 1
                state.trim(cutoff)
        self._pending = []

    @property
    def latest_time(self) -> float:
        """The engine clock: the latest event time processed (-inf before the first event)."""
        return self._latest

    def time_of(self, event: Any) -> float:
        """The event's own time in float seconds (ValueError when it has none)."""
        t = _seconds(_get(event, self.schema.time))
        if math.isnan(t):
            raise ValueError(f"{self.schema.time} is missing")
        return t

    def _check_order(self, t: float) -> None:
        if t < self._latest:
            raise OutOfOrderError(f"event time {t} is earlier than the latest seen ({self._latest}); feed events in time order")

    def _advance(self, t: float) -> None:
        self._check_order(t)
        if t > self._latest:
            self._commit_pending()
            self._latest = t

    def _sweep_labels(self) -> None:
        """Drop fraud labels that no later event can count (arrived before the 30-day window of the latest time)."""
        cutoff = self._latest - KNOWN_FRAUD_WINDOW
        for table in self._fraud_labels.values():
            for k in list(table):
                ls = table[k]
                del ls[: bisect_left(ls, cutoff)]
                if not ls:
                    del table[k]

    def observe_label(
        self, event_id: Any, label: float | int | None, label_time: Any, *, entities: Mapping[str, Any] | None = None
    ) -> None:
        """Record that the label of an earlier event arrived at ``label_time``. Only fraud labels (1) change features.

        The entities of the labelled event come from the engine's memory of it; pass ``entities`` (id column -> value)
        for an event this engine never saw, for instance after a restart.
        """
        if not self.spec.use_labels or label is None or not float(label) == 1.0:
            return
        lt = _seconds(label_time)
        if math.isnan(lt):
            return
        keys = {e: _key(v) for e, v in entities.items()} if entities is not None else self._event_keys.get(event_id)
        if keys is None:
            raise KeyError(f"event {event_id!r} was not seen by this engine; pass entities=")
        for e, k in keys.items():
            if k is not None and e in self._fraud_labels:
                ls = self._fraud_labels[e].setdefault(k, [])
                insort(ls, lt)
                del ls[: bisect_left(ls, self._latest - KNOWN_FRAUD_WINDOW)]  # no later event can count an older label
                if not ls:
                    del self._fraud_labels[e][k]

    # -- features --------------------------------------------------------------------------------------------------------

    def _features(self, t: float, amount: float, keys: dict[str, Any], rail: Any) -> dict[str, float]:
        spec = self.spec
        out: dict[str, float] = {
            "amount": amount,
            "log_amount": float(np.log1p(np.clip(np.float64(amount), 0, None))),
            "hour": float((np.float64(t) % 86400.0) // 3600.0),
        }
        for r in spec.rails:
            out[f"rail_{r}"] = 1.0 if rail == r else 0.0
        nan = math.nan
        for e in spec.entities:
            k = keys[e]
            h = self._hist[e].get(k) if k is not None else None
            if k is None:
                vals = {"n_prior": nan, "secs_since_prev": nan, "amt_ratio": nan}
                for w in spec.windows:
                    vals[f"cnt_{w}"] = vals[f"amt_{w}"] = nan
                if spec.use_labels:
                    vals["known_fraud"] = nan
            else:
                n_all = h.n_all if h else 0
                lo = bisect_left(h.t, t - TRAILING_WINDOW) if h else 0
                vals = {"n_prior": float(len(h.t) - lo) if h else 0.0}
                vals["secs_since_prev"] = t - h.last_t if h and n_all else nan
                mean = (h.sum_all / n_all) if h and n_all else nan
                vals["amt_ratio"] = amount / mean if n_all and mean > 0 else nan
                for w, secs in spec.windows.items():
                    if h:
                        lo = bisect_left(h.t, t - secs)
                        vals[f"cnt_{w}"] = float(len(h.t) - lo)
                        vals[f"amt_{w}"] = h.cum[-1] - h.before(lo)
                    else:
                        vals[f"cnt_{w}"] = 0.0
                        vals[f"amt_{w}"] = 0.0
                if spec.use_labels:
                    ls = self._fraud_labels[e].get(k)
                    vals["known_fraud"] = float(bisect_left(ls, t) - bisect_left(ls, t - KNOWN_FRAUD_WINDOW)) if ls else 0.0
            for name, v in vals.items():
                out[f"{e}_{name}"] = v
        for (e, o), table in self._pairs.items():
            ke = keys[e]
            if ke is None:
                out[f"{e}_distinct_{o}"] = nan
                continue
            state = table.get(ke)
            if state is None:
                out[f"{e}_distinct_{o}"] = 0.0
            else:
                out[f"{e}_distinct_{o}"] = float(state.distinct_since(t - TRAILING_WINDOW))
        return {c: out[c] for c in self.columns}

    def _read(self, event: Any, at: float | None = None) -> tuple[float, float, dict[str, Any], Any]:
        t = self.time_of(event) if at is None else float(at)
        amount = float(_get(event, self.schema.amount))
        if not math.isfinite(amount):
            raise ValueError(f"{self.schema.amount} must be finite")
        rail = _get(event, self.schema.rail)
        rail = getattr(rail, "value", rail)
        keys = {e: _key(_get(event, e)) for e in self.spec.entities}
        return t, amount, keys, rail

    def peek(self, event: Any, *, at: float | None = None, see_pending: bool = False) -> dict[str, float]:
        """Features for ``event`` from the state so far; nothing is recorded and the clock does not move."""
        t, amount, keys, rail = self._read(event, at)
        self._check_order(t)
        if (t > self._latest or see_pending) and self._pending:
            view = copy.deepcopy(self)  # the pending events become visible at t; do that on a copy
            view._commit_pending()
            return view._features(t, amount, keys, rail)
        return self._features(t, amount, keys, rail)

    def process(self, event: Any, *, at: float | None = None, see_pending: bool = False) -> dict[str, float]:
        """Features for ``event``, then record it so later events see it.

        ``see_pending=True`` first commits the events waiting at the latest time, so this event sees them (see the class doc).
        """
        t, amount, keys, rail = self._read(event, at)
        self._advance(t)
        if see_pending:
            self._commit_pending()
        out = self._features(t, amount, keys, rail)
        self._pending.append((t, amount, keys))
        if self.max_pending is not None and len(self._pending) >= self.max_pending:
            self._commit_pending()
        if self.spec.use_labels:
            eid = _get(event, self.schema.event_id)
            if eid is not None:
                self._event_keys[eid] = keys
        self.n_events += 1
        if self.n_events % _SWEEP_EVERY == 0:
            self._sweep_labels()
        return out

    def process_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run a frame through ``process`` in time order and return the features aligned to ``df.index``."""
        order = np.argsort(df[self.schema.time].to_numpy(), kind="stable")
        records = df.iloc[order].to_dict("records")
        rows = [self.process(r) for r in records]
        out = pd.DataFrame(rows, index=df.index[order], columns=self.columns)
        return out.reindex(df.index)
