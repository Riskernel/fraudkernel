"""Per-event "as of this event" graph queries over a whole event stream, vectorised.

A :class:`GraphIndex` is built once from an event frame. Its methods answer, for every event (or any chosen subset of rows),
what the graph looked like strictly before that event's own time: how many earlier events were on the same account-entity
edge, how many distinct accounts had touched the event's device or merchant, which accounts those were. No query reads the
event itself, any later event, or any label.

Cost: building a link kind sorts the events once, O(n log n); each query is O(rows) plus one ``searchsorted`` per row, with no
Python loop over rows. Expanding neighbour lists (:meth:`Neighbourhood.expand`) costs O(total neighbours returned).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..features.schema import to_seconds
from ._core import STRIDE, entity_keys, prior_in_group, time_ranks, to_t_seconds
from .entity_graph import EntityGraph

__all__ = ["EdgeStats", "GraphIndex", "GraphView", "Neighbourhood"]

_NEEDED = ("event_time", "account_id", "amount")


@dataclass(frozen=True)
class EdgeStats:
    """Per query event: what the account-to-entity edge held strictly before the event (arrays, one value per row)."""

    n_prior: np.ndarray  # int64: earlier events on this very edge (0 when the account never touched the entity)
    amount_prior: np.ndarray  # float64: their summed amount (a float sum: equal to within rounding noise, about 1e-12 relative)
    first_seen: np.ndarray  # float64 seconds of the edge's first event, NaN when n_prior == 0
    last_seen: np.ndarray  # float64 seconds of the edge's latest earlier event, NaN when n_prior == 0


@dataclass(frozen=True)
class Neighbourhood:
    """Variable-length neighbour lists as ranges into one sorted member array (no per-row Python objects).

    Row ``i``'s neighbours are ``members[lo[i]:hi[i]]``, ordered by the time each neighbour was first linked, oldest first, so the
    last ``k`` entries of a range are the ``k`` most recent. ``members`` holds node keys (``type_code * 2**40 + id``); use ``ids``
    and ``types``. ``first_seen`` is parallel to ``members``.
    """

    lo: np.ndarray
    hi: np.ndarray
    members: np.ndarray
    first_seen: np.ndarray

    @property
    def degree(self) -> np.ndarray:
        """Number of neighbours per row."""
        return self.hi - self.lo

    @property
    def ids(self) -> np.ndarray:
        """Original ids of all members (parallel to ``members``)."""
        return self.members % STRIDE

    @property
    def types(self) -> np.ndarray:
        """Node-type codes (see ``NODE_TYPES``) of all members."""
        return (self.members // STRIDE).astype("int8")

    def of(self, i: int) -> np.ndarray:
        """Member keys of row ``i``."""
        return self.members[self.lo[i] : self.hi[i]]

    def expand(self, max_per_row: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Flatten to (row, position) pairs: ``position`` indexes ``members``, ``row`` says which query row it belongs to.

        With ``max_per_row`` only the most recent that many neighbours of each row are kept. Vectorised.
        """
        cnt = self.degree if max_per_row is None else np.minimum(self.degree, max_per_row)
        total = int(cnt.sum())
        row = np.repeat(np.arange(cnt.size, dtype="int64"), cnt)
        starts = np.cumsum(cnt) - cnt
        pos = (self.hi - cnt)[row] + (np.arange(total, dtype="int64") - starts[row])
        return row, pos


class _Link:
    """Per-kind precomputation: account and entity codes per event, the edge table and two sorted neighbour tables."""

    def __init__(self, idx: GraphIndex, kind: str) -> None:
        self.keys = entity_keys(idx.events, kind)
        valid = self.keys >= 0
        self.ent_keys, ent_code = np.unique(self.keys[valid], return_inverse=True)
        self.ent_code = np.full(idx.n_events, -1, dtype="int64")
        self.ent_code[valid] = ent_code
        n_ent = max(int(self.ent_keys.size), 1)
        pair = np.where(valid, idx.acc_code * n_ent + self.ent_code, -1)
        self.prior = prior_in_group(pair, idx.rank, idx.amount)
        # edge table: first rank of each (account, entity) pair, which equals its first event
        vrows = np.flatnonzero(valid)
        order_rank = np.lexsort((idx.rank[vrows], pair[vrows]))
        ps = pair[vrows][order_rank]
        starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]]) if ps.size else np.zeros(0, dtype="int64")
        e_first = idx.rank[vrows][order_rank][starts]
        e_pair = ps[starts]
        e_acc, e_ent = e_pair // n_ent, e_pair % n_ent
        r1 = idx.n_rank + 1
        o = np.argsort(e_ent * r1 + e_first, kind="stable")  # entity -> accounts, by first_seen
        self.ent_adj_key = (e_ent * r1 + e_first)[o]
        self.ent_adj_member = idx.acc_keys[e_acc[o]]
        self.ent_adj_first = e_first[o]
        o = np.argsort(e_acc * r1 + e_first, kind="stable")  # account -> entities, by first_seen
        self.acc_adj_key = (e_acc * r1 + e_first)[o]
        self.acc_adj_member = self.ent_keys[e_ent[o]]
        self.acc_adj_first = e_first[o]


def _range(keys: np.ndarray, grp: np.ndarray, r: np.ndarray, n_rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Index range of the entries of group ``grp`` whose first rank is below ``r`` in a (group, rank)-sorted key array."""
    base = np.where(grp >= 0, grp, 0) * (n_rank + 1)
    lo = np.searchsorted(keys, base, side="left")
    hi = np.searchsorted(keys, base + r, side="left")
    bad = grp < 0
    return np.where(bad, 0, lo).astype("int64"), np.where(bad, 0, hi).astype("int64")


class GraphIndex:
    """All per-event graph queries over one event stream. See the module docstring for the contract and cost.

    ``events`` needs ``event_time``, ``account_id`` and ``amount``; ``device_id``, ``ip_id``, ``counterparty_id`` and
    ``counterparty_type`` add
    link kinds. Rows may be in any order; every method returns arrays aligned to ``rows`` (positions in this frame; default all).
    Link kinds: ``device``, ``ip``, ``counterparty`` (all typed counterparties) or a single counterparty node type (``merchant``,
    ``payout_method``, ``account`` for account-to-account transfers, ...).
    """

    def __init__(self, events: pd.DataFrame) -> None:
        missing = [c for c in _NEEDED if c not in events.columns]
        if missing:
            raise ValueError(f"events lack required column(s) {missing}")
        self.events = events.reset_index(drop=True)
        self.t = to_seconds(self.events["event_time"])
        self.rank, self.times = time_ranks(self.t)
        self.n_rank = int(self.times.size)
        self.n_events = len(self.events)
        self.amount = self.events["amount"].to_numpy(dtype="float64")
        acc = self.events["account_id"].to_numpy(dtype="int64")
        if acc.size and (acc.min() < 0 or acc.max() >= STRIDE):
            raise ValueError("account_id must lie in [0, 2**40)")
        self.acc_keys, self.acc_code = np.unique(acc, return_inverse=True)  # account node key == account id
        self.acc_code = self.acc_code.astype("int64").ravel()
        self._links: dict[str, _Link] = {}

    def _link(self, kind: str) -> _Link:
        if kind not in self._links:
            self._links[kind] = _Link(self, kind)
        return self._links[kind]

    def _rows(self, rows: np.ndarray | None) -> np.ndarray:
        return np.arange(self.n_events) if rows is None else np.asarray(rows, dtype="int64")

    # -- queries aligned to event rows -------------------------------------------------------------------------------

    def edge_stats(self, kind: str, rows: np.ndarray | None = None) -> EdgeStats:
        """What each event's own (account, entity) edge held strictly before the event.

        Rows without an entity: 0, 0.0, NaN, NaN.
        """
        r = self._rows(rows)
        p = self._link(kind).prior
        first = np.where(p["first"][r] >= 0, self.times[np.maximum(p["first"][r], 0)], np.nan)
        last = np.where(p["last"][r] >= 0, self.times[np.maximum(p["last"][r], 0)], np.nan)
        return EdgeStats(p["n"][r], p["amount"][r], first, last)

    def entity_accounts(self, kind: str, rows: np.ndarray | None = None) -> Neighbourhood:
        """Accounts that had touched each event's entity strictly before the event (including its own account, if it had)."""
        lk, r = self._link(kind), self._rows(rows)
        lo, hi = _range(lk.ent_adj_key, lk.ent_code[r], self.rank[r], self.n_rank)
        return Neighbourhood(lo, hi, lk.ent_adj_member, self.times[lk.ent_adj_first])

    def account_entities(self, kind: str, rows: np.ndarray | None = None) -> Neighbourhood:
        """Entities of this kind that each event's account had touched strictly before the event."""
        lk, r = self._link(kind), self._rows(rows)
        lo, hi = _range(lk.acc_adj_key, self.acc_code[r], self.rank[r], self.n_rank)
        return Neighbourhood(lo, hi, lk.acc_adj_member, self.times[lk.acc_adj_first])

    def entity_degree(self, kind: str, rows: np.ndarray | None = None, *, exclude_self: bool = False) -> np.ndarray:
        """Distinct accounts that touched each event's entity before the event; ``exclude_self`` drops the event's own account."""
        d = self.entity_accounts(kind, rows).degree
        if exclude_self:
            d = d - (self.edge_stats(kind, rows).n_prior > 0)
        return d

    def account_degree(self, kind: str, rows: np.ndarray | None = None) -> np.ndarray:
        """Distinct entities of this kind that each event's account touched before the event."""
        return self.account_entities(kind, rows).degree

    # -- queries at arbitrary (node, time) points: the second hop of a path --------------------------------------------

    def _at(self, lk_keys: np.ndarray, node_keys: Any, t: Any) -> tuple[np.ndarray, np.ndarray]:
        q = np.atleast_1d(np.asarray(node_keys, dtype="int64"))
        if lk_keys.size:
            pos = np.minimum(np.searchsorted(lk_keys, q), lk_keys.size - 1)
            code = np.where((q >= 0) & (lk_keys[pos] == q), pos, -1)
        else:
            code = np.full(q.shape, -1)
        tt = np.broadcast_to(to_t_seconds(t), q.shape)
        return code.astype("int64"), np.searchsorted(self.times, tt, side="left").astype("int64")

    def accounts_at(self, kind: str, entity_node_keys: Any, t: Any) -> Neighbourhood:
        """Accounts that touched the given entity node keys strictly before ``t`` (one time or one per key)."""
        lk = self._link(kind)
        code, r = self._at(lk.ent_keys, entity_node_keys, t)
        lo, hi = _range(lk.ent_adj_key, code, r, self.n_rank)
        return Neighbourhood(lo, hi, lk.ent_adj_member, self.times[lk.ent_adj_first])

    def entities_at(self, kind: str, account_ids: Any, t: Any) -> Neighbourhood:
        """Entities of this kind that the given accounts touched strictly before ``t`` (one time or one per account)."""
        lk = self._link(kind)
        code, r = self._at(self.acc_keys, account_ids, t)
        lo, hi = _range(lk.acc_adj_key, code, r, self.n_rank)
        return Neighbourhood(lo, hi, lk.acc_adj_member, self.times[lk.acc_adj_first])

    def snapshot(self, t: Any) -> EntityGraph:
        """The :class:`EntityGraph` of this stream strictly before ``t``."""
        return EntityGraph.as_of(self.events, t)


@dataclass(frozen=True)
class GraphView:
    """A :class:`GraphIndex` bound to the rows a detector is asked about: every method answers for exactly those rows.

    This is what ``TrainView.graph`` and ``ScoreView.graph`` hold. It carries no labels. ``rows`` are positions in
    ``index.events``, aligned to the view's own ``events``; ``cutoff`` is the default time of :meth:`snapshot`.
    """

    index: GraphIndex
    rows: np.ndarray
    cutoff: float | None = None

    def __len__(self) -> int:
        return int(self.rows.size)

    def edge_stats(self, kind: str) -> EdgeStats:
        """:meth:`GraphIndex.edge_stats` for this view's rows."""
        return self.index.edge_stats(kind, self.rows)

    def entity_accounts(self, kind: str) -> Neighbourhood:
        """:meth:`GraphIndex.entity_accounts` for this view's rows."""
        return self.index.entity_accounts(kind, self.rows)

    def account_entities(self, kind: str) -> Neighbourhood:
        """:meth:`GraphIndex.account_entities` for this view's rows."""
        return self.index.account_entities(kind, self.rows)

    def entity_degree(self, kind: str, *, exclude_self: bool = False) -> np.ndarray:
        """:meth:`GraphIndex.entity_degree` for this view's rows."""
        return self.index.entity_degree(kind, self.rows, exclude_self=exclude_self)

    def account_degree(self, kind: str) -> np.ndarray:
        """:meth:`GraphIndex.account_degree` for this view's rows."""
        return self.index.account_degree(kind, self.rows)

    def snapshot(self, t: Any = None) -> EntityGraph:
        """The graph strictly before ``t`` (default: the view's cutoff, which a score view does not have, so pass ``t`` there)."""
        when = self.cutoff if t is None else t
        if when is None:
            raise ValueError("this view has no cutoff: pass t")
        return self.index.snapshot(when)
