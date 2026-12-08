"""Time-decayed network exposure: a personalised PageRank on the account, counterparty and event (tripartite) graph.

Every event is a node joined to its account node and, when it has one, its counterparty node, with the edge weight
w = exp(-gamma * h) where h is the event's age in days at the snapshot time. Confirmed fraud events seed the restart vector
with exp(-gamma * h_label) (h_label is the time since the label was known). The iteration is

    xi <- alpha * Q xi + (1 - alpha) * z

with Q the column-normalised weight matrix of the tripartite graph and z the restart vector scaled to sum to 1. Q is never
built as a matrix: one pass sends each event's score to its endpoints (an equal split) and one pass sends each node's score
back to its events in proportion to their weights, both with ``numpy.bincount``. Every column of Q sums to 1, so the total
score is conserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DAY_MS", "ExposureSnapshot", "build_snapshot", "gamma_for_window"]

DAY_MS = 86_400_000


def gamma_for_window(window_days: float) -> float:
    """Decay rate per day under which an event at the edge of the window keeps 1 percent of its weight."""
    return float(np.log(100.0) / window_days)


@dataclass
class ExposureSnapshot:
    """Exposure scores of one snapshot (one window length, one time), with the lookups a new event needs."""

    node_keys: np.ndarray  # sorted unique node keys present in the window
    xi_node: np.ndarray  # exposure per node
    s_node: np.ndarray  # total edge weight per node (the "busyness" of the node)
    pair_keys: np.ndarray  # sorted (account node, counterparty node) pair codes seen in the window
    xi_pair: np.ndarray  # exposure of the most recent event of each pair
    n_events: int
    n_seeds: int
    iterations: int
    mass: float  # total exposure over all nodes and events (1 when there is a seed, 0 when there is none)

    def _node(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.node_keys.size == 0:
            return np.zeros(keys.size, dtype="int64"), np.zeros(keys.size, dtype=bool)
        i = np.minimum(np.searchsorted(self.node_keys, keys), self.node_keys.size - 1)
        return i, (self.node_keys[i] == keys) & (keys >= 0)

    def features(self, account: np.ndarray, counterparty: np.ndarray) -> np.ndarray:
        """Per query event: (account exposure, counterparty exposure, event exposure), each 0 for an unseen node.

        The event exposure is the stored exposure of the latest event of the same (account, counterparty) pair when there is
        one, and otherwise the local blend xi_account / (S_account + 1) + xi_counterparty / (S_counterparty + 1).
        """
        n = account.size
        out = np.zeros((n, 3), dtype="float64")
        if self.node_keys.size == 0 or n == 0:
            return out
        ia, oka = self._node(account)
        ic, okc = self._node(counterparty)
        xa = np.where(oka, self.xi_node[ia], 0.0)
        xc = np.where(okc, self.xi_node[ic], 0.0)
        blend = np.where(oka, xa / (self.s_node[ia] + 1.0), 0.0) + np.where(okc, xc / (self.s_node[ic] + 1.0), 0.0)
        tx = blend
        if self.pair_keys.size:
            pk = ia.astype("int64") * self.node_keys.size + ic
            j = np.minimum(np.searchsorted(self.pair_keys, pk), self.pair_keys.size - 1)
            seen = oka & okc & (self.pair_keys[j] == pk)
            tx = np.where(seen, self.xi_pair[j], blend)
        out[:, 0], out[:, 1], out[:, 2] = xa, xc, tx
        return out


def build_snapshot(
    account: np.ndarray,
    counterparty: np.ndarray,
    t_ms: np.ndarray,
    seed_since_ms: np.ndarray,
    snapshot_ms: int,
    gamma: float,
    *,
    alpha: float = 0.85,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> ExposureSnapshot:
    """Run the exposure iteration on the events of one window.

    ``account`` and ``counterparty`` are node keys (counterparty -1 means none) of the events inside the window, all strictly
    before ``snapshot_ms``; ``seed_since_ms`` is the time each event's fraud label was known (the label time), or a negative
    number for an event that is not a confirmed fraud. Ages are in days.
    """
    n = int(account.size)
    if n == 0:
        e = np.zeros(0)
        return ExposureSnapshot(np.zeros(0, dtype="int64"), e, e, np.zeros(0, dtype="int64"), e, 0, 0, 0, 0.0)
    has = counterparty >= 0
    keys = np.unique(np.concatenate([account, counterparty[has]]))
    a = np.searchsorted(keys, account)
    b = np.where(has, np.searchsorted(keys, np.where(has, counterparty, keys[0])), 0)
    n_nodes = keys.size
    w = np.exp(-gamma * np.maximum(snapshot_ms - t_ms, 0) / DAY_MS)
    s_node = np.bincount(a, weights=w, minlength=n_nodes) + np.bincount(b[has], weights=w[has], minlength=n_nodes)
    seeded = seed_since_ms >= 0
    z = np.where(seeded, np.exp(-gamma * np.maximum(snapshot_ms - seed_since_ms, 0) / DAY_MS), 0.0)
    z_sum = float(z.sum())
    z_tx = z / z_sum if z_sum > 0 else z
    deg = 1.0 + has
    xi_tx = z_tx.copy()
    xi_node = np.zeros(n_nodes)
    iterations = 0
    if z_sum > 0:
        wa = w / s_node[a]
        wb = np.where(has, w / s_node[b], 0.0)
        for iterations in range(1, max_iter + 1):  # noqa: B007
            share = xi_tx / deg
            new_node = alpha * (
                np.bincount(a, weights=share, minlength=n_nodes) + np.bincount(b[has], weights=share[has], minlength=n_nodes)
            )
            new_tx = alpha * (wa * xi_node[a] + wb * xi_node[b]) + (1.0 - alpha) * z_tx
            change = float(np.abs(new_node - xi_node).sum() + np.abs(new_tx - xi_tx).sum())
            xi_node, xi_tx = new_node, new_tx
            if change < tol:
                break
    mass = float(xi_node.sum() + xi_tx.sum())
    pair_keys = np.zeros(0, dtype="int64")
    xi_pair = np.zeros(0)
    if has.any():
        idx = np.flatnonzero(has)
        pk = a[idx].astype("int64") * n_nodes + b[idx]
        order = np.lexsort((t_ms[idx], pk))  # by pair, then time: the last row of each pair is its most recent event
        pks, rows = pk[order], idx[order]
        last = np.concatenate([pks[1:] != pks[:-1], [True]])
        pair_keys, xi_pair = pks[last], xi_tx[rows[last]]
    return ExposureSnapshot(keys, xi_node, s_node, pair_keys, xi_pair, n, int(seeded.sum()), iterations, mass)
