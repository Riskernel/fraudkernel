"""Path rows for the graph gradient boosting detector: every scored event becomes a small set of paths.

A path starts at the scored event's account (the head), may step to one entity the event links the account to (device, IP
address or
counterparty, the first hop) and from there to one other account that had touched that entity (the second hop). The graph is the
point-in-time graph: every query reads only events strictly before the scored event's own time, through
:class:`~fraudkernel.graph.GraphIndex.accounts_at` and ``entities_at``. These are queries at an arbitrary (node, time)
point, so the
same code serves an event that is inside the index (a benchmark stream) and one that is not (a lone live event).

The paths of one event are: the head alone (length 0), each first hop (length 1), and each first hop followed by up to
``max_paths_per_entity`` other accounts (length 2), most recently linked first. A path never repeats a node. The weight of
a path is 1 / (number of paths of its event): the paper's "uniform" path probability, so the weights of an event sum to 1.

Cost: building the rows is O(events + paths) numpy work and a few vectorised searchsorted queries; there is no Python loop over
events or paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraudkernel.features.schema import to_seconds
from fraudkernel.graph import GraphIndex
from fraudkernel.graph._core import STRIDE, entity_keys

__all__ = ["GRAPH_COLUMNS", "KINDS", "PathSet", "build_paths"]

KINDS: tuple[str, ...] = ("device", "ip", "counterparty")
_N1 = ("known", "edge_age_s", "node_degree", "node_age_s")  # per first-hop kind
_N2 = ("edge_age_s", "acc_deg_device", "acc_deg_ip", "acc_deg_counterparty")  # per second-hop kind
_N1_BASE = 0
_TYPE_COL = len(KINDS) * len(_N1)  # the counterparty's node-type code, one column
_N2_BASE = _TYPE_COL + 1

# Column names of the path block: first-hop blocks (one per link kind, NaN where the kind does not match), then the
# counterparty node type, then second-hop blocks (one per link kind). The head block (the event's point-in-time features) is
# prepended by the detector as "H:<name>".
GRAPH_COLUMNS: tuple[str, ...] = (
    *(f"N1:{k}:{f}" for k in KINDS for f in _N1),
    "N1:counterparty:node_type",
    *(f"N2:{k}:{f}" for k in KINDS for f in _N2),
)


@dataclass(frozen=True)
class PathSet:
    """The path rows of a batch of events: row i of ``graph`` belongs to event ``event``[i]; rows are grouped by event."""

    event: np.ndarray  # int64 (n_rows,) position of the scored event in the batch, non-decreasing
    graph: np.ndarray  # float32 (n_rows, len(GRAPH_COLUMNS)); NaN is the missing marker
    n_paths: np.ndarray  # int64 (n_events,) paths per event, at least 1 (the head alone)

    @property
    def weights(self) -> np.ndarray:
        """Uniform path weight per row: 1 / (paths of its event). They sum to 1 over each event's rows."""
        return 1.0 / self.n_paths[self.event]

    @property
    def starts(self) -> np.ndarray:
        """Index of the first row of each event."""
        return np.cumsum(self.n_paths) - self.n_paths


def _own_edge(index: GraphIndex, kind: str, acc: np.ndarray, ekey: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(known, first_seen) of the edge account -> entity as of time t, for rows that have an entity (aligned to the inputs)."""
    nb = index.entities_at(kind, acc, t)
    row, pos = nb.expand()
    hit = nb.members[pos] == ekey[row]
    known = np.zeros(acc.size, dtype=bool)
    first = np.full(acc.size, np.nan)
    known[row[hit]] = True
    first[row[hit]] = nb.first_seen[pos[hit]]
    return known, first


def build_paths(index: GraphIndex, events: pd.DataFrame, max_paths_per_entity: int = 3) -> PathSet:
    """The path rows of ``events`` as seen by ``index`` (graph features as of each event; never reads the event itself)."""
    n = len(events)
    ncol = len(GRAPH_COLUMNS)
    t_all = np.asarray(to_seconds(pd.Series(events["event_time"])), dtype="float64")
    acc_all = events["account_id"].to_numpy(dtype="int64")
    ev: list[np.ndarray] = [np.arange(n, dtype="int64")]  # the head-alone rows
    blocks: list[np.ndarray] = [np.full((n, ncol), np.nan, dtype="float32")]
    for kk, kind in enumerate(KINDS):
        ekey = entity_keys(events, kind)
        sel = np.flatnonzero(ekey >= 0)
        if sel.size == 0:
            continue
        t, acc, ek = t_all[sel], acc_all[sel], ekey[sel]
        known, first = _own_edge(index, kind, acc, ek, t)
        nb = index.accounts_at(kind, ek, t)
        deg = nb.degree
        if nb.first_seen.size:
            first_any = np.where(deg > 0, nb.first_seen[np.minimum(nb.lo, nb.first_seen.size - 1)], np.nan)
        else:
            first_any = np.full(sel.size, np.nan)
        g1 = np.full((sel.size, ncol), np.nan, dtype="float32")
        b = _N1_BASE + kk * len(_N1)
        g1[:, b] = known
        g1[:, b + 1] = t - first
        g1[:, b + 2] = deg - known  # distinct accounts other than the head that touched the entity before t
        g1[:, b + 3] = t - first_any
        if kind == "counterparty":
            g1[:, _TYPE_COL] = ek // STRIDE
        ev.append(sel)
        blocks.append(g1)
        # second hop: the most recently linked other accounts of this entity (the head account and the entity itself excluded)
        row, pos = nb.expand(max_per_row=max_paths_per_entity + 1)
        member = nb.members[pos]
        keep = (member != acc[row]) & (member != ek[row])
        row, pos, member = row[keep], pos[keep], member[keep]
        if row.size:
            cnt = np.bincount(row, minlength=sel.size)
            from_end = np.cumsum(cnt)[row] - np.arange(row.size) - 1
            m = from_end < max_paths_per_entity
            row, pos, member = row[m], pos[m], member[m]
        if row.size == 0:
            continue
        tt = t[row]
        g2 = g1[row].copy()
        c = _N2_BASE + kk * len(_N2)
        g2[:, c] = tt - nb.first_seen[pos]
        for j, other in enumerate(KINDS):
            g2[:, c + 1 + j] = index.entities_at(other, member, tt).degree
        ev.append(sel[row])
        blocks.append(g2)
    event = np.concatenate(ev)
    order = np.argsort(event, kind="stable")  # head row first, then first hops, then second hops, within each event
    graph = np.concatenate(blocks)[order]
    event = event[order]
    return PathSet(event=event, graph=graph, n_paths=np.bincount(event, minlength=n).astype("int64"))
