"""Shared numpy kernels for the graph and sequence packages: node keys, dense time ranks, grouped as-of statistics.

Every as-of statistic compares dense integer time ranks (never float or nanosecond arithmetic on composite keys), so the
comparison is exact and "strictly earlier" means strictly earlier: events with the same timestamp never see each other.
All kernels cost one sort (O(n log n)) plus O(n) passes; none loops over rows in Python.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "NODE_TYPES",
    "STRIDE",
    "entity_keys",
    "group_runs",
    "node_key",
    "prior_in_group",
    "time_ranks",
    "to_t_seconds",
]

STRIDE = 1 << 40  # a node key is node_type_code * STRIDE + id, so ids must lie in [0, 2**40)
# Node types in a fixed order, so type codes are stable across graphs. A counterparty has the node type of its
# counterparty_type; type "account" is the account id space (a transfer to an account is an edge to that account's node).
NODE_TYPES: tuple[str, ...] = (
    "account", "device", "ip", "merchant", "external", "payout_method", "promo", "wallet", "exchange", "bank_account", "payee",
    "other",
)  # fmt: skip
_CODE = {n: i for i, n in enumerate(NODE_TYPES)}
_OTHER = _CODE["other"]


def node_key(node_type: str, ids: Any) -> np.ndarray:
    """Node keys for ``ids`` of one node type (the key is ``type_code * 2**40 + id``; negative ids give -1)."""
    if node_type not in _CODE:
        raise ValueError(f"unknown node type {node_type!r}; choose from {list(NODE_TYPES)}")
    a = np.asarray(ids, dtype="int64")
    if a.size and a.max() >= STRIDE:
        raise ValueError("ids must be below 2**40")
    return np.where(a >= 0, _CODE[node_type] * STRIDE + a, -1)


def _ids(col: pd.Series) -> np.ndarray:
    a = col.to_numpy(dtype="int64")
    if a.size and a.max() >= STRIDE:
        raise ValueError("entity ids must be below 2**40")
    return a


def entity_keys(events: pd.DataFrame, kind: str) -> np.ndarray:
    """Per-event node key of the entity an event links its account to, or -1 when it has none.

    ``kind`` is ``device``, ``ip``, ``counterparty`` (every typed counterparty) or one counterparty node type such as
    ``merchant``.
    A counterparty with id below 0 or type ``none`` has no entity; an unknown ``counterparty_type`` maps to node type ``other``.
    """
    if kind in ("device", "ip"):
        col = f"{kind}_id"
        if col not in events.columns:
            return np.full(len(events), -1, dtype="int64")
        return node_key(kind, _ids(events[col]))
    if kind != "counterparty" and (kind not in _CODE or kind in ("device", "ip")):
        raise ValueError(f"unknown link kind {kind!r}; use device, ip, counterparty or a counterparty node type")
    if "counterparty_id" not in events.columns or "counterparty_type" not in events.columns:
        return np.full(len(events), -1, dtype="int64")
    cid = _ids(events["counterparty_id"])
    ct = events["counterparty_type"]
    if isinstance(ct.dtype, pd.CategoricalDtype):
        cats, codes = list(ct.cat.categories), ct.cat.codes.to_numpy()
    else:
        codes, uniq = pd.factorize(ct.astype("object"))
        cats = list(uniq)
    lut = np.array([-1 if str(c) == "none" else _CODE.get(str(c), _OTHER) for c in cats] + [-1], dtype="int64")
    tcode = lut[np.where(codes < 0, len(cats), codes)]
    ok = (cid >= 0) & (tcode >= 0)
    if kind != "counterparty":
        ok &= tcode == _CODE[kind]
    return np.where(ok, tcode * STRIDE + cid, -1)


def to_t_seconds(t: Any) -> np.ndarray:
    """A time or array of times (float seconds, datetime, Timestamp, datetime64) as float64 seconds, the unit of event times."""
    if isinstance(t, (pd.Timestamp, _dt.datetime, np.datetime64)):
        return np.asarray(pd.Timestamp(t).value / 1e9, dtype="float64")
    a = np.asarray(t)
    if np.issubdtype(a.dtype, np.datetime64) or a.dtype == object:
        return pd.to_datetime(pd.Series(a.ravel())).astype("datetime64[ns]").astype("int64").to_numpy().reshape(a.shape) / 1e9
    return a.astype("float64")


def time_ranks(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dense rank of each time among the distinct times, the sorted distinct times)."""
    uniq, inv = np.unique(t, return_inverse=True)
    return inv.astype("int64").ravel(), uniq


def group_runs(group: np.ndarray, rank: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order rows by (group, rank) and locate each row's group start and the start of its equal-rank run.

    Rows with group < 0 are left out. Returns ``(valid, order, gstart, rstart, rank_sorted)``: ``valid`` are the row positions
    kept; ``order`` sorts them; for the k-th sorted row, ``gstart[k]`` is the sorted index of its group's first row and
    ``rstart[k]`` the sorted index of the first row sharing its (group, rank), so the rows strictly earlier in the same group
    are sorted indices ``gstart[k] .. rstart[k]-1``.
    """
    valid = np.flatnonzero(group >= 0)
    g, r = group[valid], rank[valid]
    order = np.lexsort((r, g))
    gs, rs = g[order], r[order]
    m = order.size
    if m == 0:
        e = np.zeros(0, dtype="int64")
        return valid, order, e, e, rs
    idx = np.arange(m, dtype="int64")
    newgrp = np.empty(m, dtype=bool)
    newgrp[0] = True
    newgrp[1:] = gs[1:] != gs[:-1]
    newrun = newgrp.copy()
    newrun[1:] |= rs[1:] != rs[:-1]
    gstart = np.maximum.accumulate(np.where(newgrp, idx, 0))
    rstart = np.maximum.accumulate(np.where(newrun, idx, 0))
    return valid, order, gstart, rstart, rs


def prior_in_group(group: np.ndarray, rank: np.ndarray, amount: np.ndarray) -> dict[str, np.ndarray]:
    """For each row, statistics over the rows of its group that are strictly earlier (rank smaller).

    Returns ``n`` (count), ``amount`` (sum), ``first`` and ``last`` (time ranks of the earliest and latest earlier row, -1 when
    there is none), all in the original row order; rows with group < 0 get 0, 0.0, -1, -1.
    """
    n = group.size
    out_n = np.zeros(n, dtype="int64")
    out_a = np.zeros(n, dtype="float64")
    out_f = np.full(n, -1, dtype="int64")
    out_l = np.full(n, -1, dtype="int64")
    valid, order, gstart, rstart, rs = group_runs(group, rank)
    if order.size:
        cnt = rstart - gstart
        has = cnt > 0
        csum = np.concatenate([[0.0], np.cumsum(amount[valid][order])])
        dest = valid[order]
        out_n[dest] = cnt
        out_a[dest] = csum[rstart] - csum[gstart]
        out_f[dest] = np.where(has, rs[gstart], -1)
        out_l[dest] = np.where(has, rs[np.maximum(rstart - 1, 0)], -1)
    return {"n": out_n, "amount": out_a, "first": out_f, "last": out_l}
