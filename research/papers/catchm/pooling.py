"""The CATCHM graph and its inductive embedding lookup (the paper's Algorithm 1).

The graph is tripartite: account nodes, merchant nodes (the event's counterparty) and transaction nodes. A transaction node has
an edge to its account and, when the event has a counterparty, to that counterparty. One artificial fraud node is linked to every
training transaction whose label had arrived by the cutoff. Node numbering: accounts, counterparties, transactions, fraud node.

A transaction that was not in the graph gets an embedding from the training transactions around it:

1. the account and the counterparty both appear in the graph and share a training transaction: the embedding of the most recent
   shared transaction;
2. else the account appears: the mean embedding of the account's training transactions;
3. else the counterparty appears: the mean embedding of the counterparty's training transactions;
4. else: the mean embedding over the graph (transaction nodes by default, every node as an option).

Every table below is built once, when the detector is fitted. A lookup is a sorted-key search and a row gather, never a scan
of the history.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .deepwalk import build_csr

__all__ = ["CASE_NAMES", "PoolingIndex", "build_graph"]

CASE_NAMES = ("shared_transaction", "account_mean", "counterparty_mean", "graph_mean")


@dataclass(frozen=True)
class Codes:
    """Compact integer ids for the account and counterparty values of one set of training events."""

    account_keys: np.ndarray  # sorted distinct account ids
    cp_keys: np.ndarray  # sorted distinct counterparty ids (>= 0)
    account: np.ndarray  # per event: index into account_keys
    cp: np.ndarray  # per event: index into cp_keys, or -1 when the event has no counterparty


def _locate(keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Index of each query value in the sorted ``keys``, or -1 when absent."""
    if len(keys) == 0:
        return np.full(len(query), -1, dtype="int64")
    idx = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    return np.where(keys[idx] == query, idx, -1).astype("int64")


def encode(account_id: np.ndarray, cp_id: np.ndarray) -> Codes:
    """A negative counterparty id means the event has no counterparty: it gets no merchant node."""
    account_keys, account = np.unique(account_id.astype("int64"), return_inverse=True)
    cp = cp_id.astype("int64")
    cp_keys = np.unique(cp[cp >= 0])
    return Codes(account_keys, cp_keys, account.astype("int64"), np.where(cp >= 0, _locate(cp_keys, cp), -1))


def build_graph(codes: Codes, fraud: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """CSR adjacency of the tripartite graph plus the fraud node; returns ``(indptr, indices, first_transaction_node)``."""
    n_a, n_m, n = len(codes.account_keys), len(codes.cp_keys), len(codes.account)
    txn = n_a + n_m + np.arange(n, dtype="int64")
    fraud_node = n_a + n_m + n
    has_cp = codes.cp >= 0
    fraud_rows = np.flatnonzero(np.asarray(fraud).astype(bool))
    src = np.concatenate([txn, txn[has_cp], np.full(len(fraud_rows), fraud_node, dtype="int64")])
    dst = np.concatenate([codes.account, n_a + codes.cp[has_cp], txn[fraud_rows]])
    indptr, indices = build_csr(fraud_node + 1, src, dst)
    return indptr, indices, n_a + n_m


def _group_means(group: np.ndarray, n_groups: int, emb: np.ndarray) -> np.ndarray:
    """Mean of ``emb`` rows per group id (rows with group < 0 are ignored); empty groups get zeros."""
    keep = group >= 0
    sums = np.zeros((n_groups, emb.shape[1]), dtype="float64")
    np.add.at(sums, group[keep], emb[keep].astype("float64"))
    counts = np.bincount(group[keep], minlength=n_groups).astype("float64")
    return (sums / np.maximum(counts, 1.0)[:, None]).astype("float32")


class PoolingIndex:
    """The lookup tables behind Algorithm 1, built once from the training transactions and their embeddings."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.a = arrays

    @classmethod
    def build(cls, codes: Codes, times: np.ndarray, emb: np.ndarray, fallback: np.ndarray) -> PoolingIndex:
        """``emb`` holds one row per training transaction; ``fallback`` is the mean used when nothing is known."""
        n_cp = len(codes.cp_keys)
        both = np.flatnonzero(codes.cp >= 0)
        pair = codes.account[both] * max(n_cp, 1) + codes.cp[both]
        order = np.lexsort((np.arange(len(both)), times[both], pair))  # by pair, then time, then row (a stable tie break)
        return cls(
            {
                "account_keys": codes.account_keys,
                "cp_keys": codes.cp_keys,
                "pair_keys": pair[order],
                "pair_row": both[order],
                "txn_emb": emb.astype("float32"),
                "account_mean": _group_means(codes.account, len(codes.account_keys), emb),
                "cp_mean": _group_means(codes.cp, n_cp, emb),
                "fallback": fallback.astype("float32"),
            }
        )

    def embed(self, account_id: np.ndarray, cp_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings (n, dim) and the case that fired (0 to 3, indexing :data:`CASE_NAMES`) for new transactions."""
        a = self.a
        acc = _locate(a["account_keys"], np.asarray(account_id, dtype="int64"))
        cp_raw = np.asarray(cp_id, dtype="int64")
        cp = np.where(cp_raw >= 0, _locate(a["cp_keys"], cp_raw), -1)
        out = np.tile(a["fallback"], (len(acc), 1))
        case = np.full(len(acc), 3, dtype="int64")
        has_cp = cp >= 0
        out[has_cp] = a["cp_mean"][cp[has_cp]]
        case[has_cp] = 2
        has_acc = acc >= 0
        out[has_acc] = a["account_mean"][acc[has_acc]]
        case[has_acc] = 1
        both = np.flatnonzero(has_acc & has_cp)
        if len(both) and len(a["pair_keys"]):
            key = acc[both] * max(len(a["cp_keys"]), 1) + cp[both]
            pos = np.searchsorted(a["pair_keys"], key, side="right") - 1
            hit = (pos >= 0) & (a["pair_keys"][np.maximum(pos, 0)] == key)
            rows = both[hit]
            out[rows] = a["txn_emb"][a["pair_row"][pos[hit]]]
            case[rows] = 0
        return out, case
