"""The entity graph as of a time: plain numpy arrays, built only from events strictly before that time."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..features.schema import to_seconds
from ._core import NODE_TYPES, STRIDE, entity_keys, to_t_seconds

if TYPE_CHECKING:  # pragma: no cover
    import scipy.sparse as sp

__all__ = ["Adjacency", "EntityGraph"]

_LINK_KINDS = ("device", "ip", "counterparty")


@dataclass(frozen=True)
class Adjacency:
    """Compressed sparse rows over nodes: the neighbours of node ``i`` are ``indices[indptr[i]:indptr[i+1]]``.

    ``edge_ids`` gives, for each stored neighbour, the row of the edge arrays it came from.
    """

    indptr: np.ndarray
    indices: np.ndarray
    edge_ids: np.ndarray

    def of(self, node: int) -> np.ndarray:
        """Neighbour node indices of ``node``."""
        return self.indices[self.indptr[node] : self.indptr[node + 1]]


@dataclass(frozen=True)
class EntityGraph:
    """A directed graph from accounts to the entities they touched, as of a time.

    **Nodes.** A node is a (node type, id) pair, listed sorted by (type, id). Node types are ``NODE_TYPES``: account, device, ip,
    and one per counterparty type (merchant, external, payout_method, promo, wallet, exchange, bank_account, payee, other). A
    counterparty of type ``account`` lives in the account id space: a transfer to account 7 is an edge to the same node as
    account 7's own events. Every other type has its own id space, so device 5 and ip 5 are different nodes. Events with id
    below 0, or counterparty type ``none``, create no edge.

    **Edges.** One edge per (source account, target node) pair: ``edge_src`` and ``edge_dst`` are node indices, ``edge_type`` is
    the node-type code of the target, ``first_seen`` and ``last_seen`` are float seconds, ``n_events`` and ``amount_sum`` count
    the events on the edge. Edges are sorted by (source key, target key).

    **As of.** ``EntityGraph.as_of(events, t)`` uses only events with time strictly below ``t``: an event at exactly ``t``,
    and any later event, is absent. Nothing else is read (no labels). Cost: O(n log n) in the number of events before ``t``.
    """

    node_type: np.ndarray  # int8 code into NODE_TYPES
    node_id: np.ndarray  # int64 original id
    edge_src: np.ndarray  # int64 node index of the account
    edge_dst: np.ndarray  # int64 node index of the target
    edge_type: np.ndarray  # int8 node-type code of the target
    first_seen: np.ndarray  # float64 seconds
    last_seen: np.ndarray  # float64 seconds
    n_events: np.ndarray  # int64
    amount_sum: np.ndarray  # float64
    as_of_time: float  # the t the graph was built for (events strictly before it)

    # -- construction -----------------------------------------------------------------------------------------------

    @classmethod
    def as_of(cls, events: pd.DataFrame, t: Any) -> EntityGraph:
        """The graph of ``events`` (needs event_time, account_id, amount; device_id, ip_id, counterparty_* are optional)
        before ``t``.

        ``t`` is float seconds (the unit of ``event_time`` after conversion, as in a benchmark cutoff), a Timestamp or a datetime.
        """
        tsec = float(to_t_seconds(t))
        sec = to_seconds(events["event_time"])
        sub = events.loc[sec < tsec]
        return cls._build(sub, to_seconds(sub["event_time"]), tsec)

    @classmethod
    def _build(cls, ev: pd.DataFrame, sec: np.ndarray, tsec: float) -> EntityGraph:
        acc = ev["account_id"].to_numpy(dtype="int64")
        if acc.size and (acc.min() < 0 or acc.max() >= STRIDE):
            raise ValueError("account_id must lie in [0, 2**40)")
        amt = ev["amount"].to_numpy(dtype="float64")
        src_l, dst_l, t_l, a_l = [], [], [], []
        for kind in _LINK_KINDS:
            k = entity_keys(ev, kind)
            ok = k >= 0
            src_l.append(acc[ok])
            dst_l.append(k[ok])
            t_l.append(sec[ok])
            a_l.append(amt[ok])
        src = np.concatenate(src_l)
        dst = np.concatenate(dst_l)
        t = np.concatenate(t_l)
        am = np.concatenate(a_l)
        keys = np.unique(np.concatenate([acc, dst]))
        order = np.lexsort((t, dst, src))
        src, dst, t, am = src[order], dst[order], t[order], am[order]
        if src.size:
            new = np.empty(src.size, dtype=bool)
            new[0] = True
            new[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
            starts = np.flatnonzero(new)
            ends = np.r_[starts[1:], src.size]
            e_src, e_dst = src[starts], dst[starts]
            first, last = t[starts], t[ends - 1]
            n_ev = (ends - starts).astype("int64")
            a_sum = np.add.reduceat(am, starts)
        else:
            e_src = e_dst = n_ev = np.zeros(0, dtype="int64")
            first = last = a_sum = np.zeros(0, dtype="float64")
        return cls(
            node_type=(keys // STRIDE).astype("int8"),
            node_id=(keys % STRIDE).astype("int64"),
            edge_src=np.searchsorted(keys, e_src).astype("int64"),
            edge_dst=np.searchsorted(keys, e_dst).astype("int64"),
            edge_type=(e_dst // STRIDE).astype("int8"),
            first_seen=first,
            last_seen=last,
            n_events=n_ev,
            amount_sum=a_sum,
            as_of_time=tsec,
        )

    # -- queries ----------------------------------------------------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return int(self.node_type.size)

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return int(self.edge_src.size)

    @property
    def node_keys(self) -> np.ndarray:
        """Sorted node keys (``type_code * 2**40 + id``), the lookup table behind :meth:`node_index`."""
        return self.node_type.astype("int64") * STRIDE + self.node_id

    def type_name(self, code: int) -> str:
        """Name of a node-type code."""
        return NODE_TYPES[int(code)]

    def node_index(self, node_type: str, ids: Any) -> np.ndarray:
        """Node indices of ``ids`` of one node type; -1 where the node is not in the graph."""
        from ._core import node_key

        q = node_key(node_type, ids)
        keys = self.node_keys
        if keys.size == 0:
            return np.full(q.shape, -1, dtype="int64")
        pos = np.minimum(np.searchsorted(keys, q), keys.size - 1)
        return np.where((q >= 0) & (keys[pos] == q), pos, -1).astype("int64")

    def adjacency(self, direction: str = "out") -> Adjacency:
        """CSR neighbours: ``out`` (account to targets), ``in`` (target to accounts) or ``both`` (undirected, with
        duplicates kept)."""
        n = self.n_nodes
        if direction == "out":
            order = np.arange(self.n_edges)
            rows, cols = self.edge_src, self.edge_dst
        elif direction == "in":
            order = np.argsort(self.edge_dst, kind="stable")
            rows, cols = self.edge_dst[order], self.edge_src[order]
        elif direction == "both":
            allrows = np.concatenate([self.edge_src, self.edge_dst])
            order0 = np.argsort(allrows, kind="stable")
            rows = allrows[order0]
            cols = np.concatenate([self.edge_dst, self.edge_src])[order0]
            order = np.concatenate([np.arange(self.n_edges)] * 2)[order0]
            return Adjacency(np.searchsorted(rows, np.arange(n + 1)).astype("int64"), cols, order)
        else:
            raise ValueError("direction must be 'out', 'in' or 'both'")
        return Adjacency(np.searchsorted(rows, np.arange(n + 1)).astype("int64"), cols, order)

    def degree(self, direction: str = "both") -> np.ndarray:
        """Edges per node (``out``, ``in`` or ``both``)."""
        ip = self.adjacency(direction).indptr
        return np.diff(ip)

    def neighbours(self, node: int, direction: str = "both") -> np.ndarray:
        """Neighbour node indices of one node."""
        return self.adjacency(direction).of(node)

    # -- exports ----------------------------------------------------------------------------------------------------

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Every array of the graph in a dict, for saving as ``.npz``."""
        return {
            "node_type": self.node_type,
            "node_id": self.node_id,
            "edge_src": self.edge_src,
            "edge_dst": self.edge_dst,
            "edge_type": self.edge_type,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "n_events": self.n_events,
            "amount_sum": self.amount_sum,
        }

    def to_scipy(self, weight: str = "n_events", *, symmetric: bool = False) -> sp.csr_matrix:
        """Sparse adjacency matrix (nodes by nodes, CSR). ``weight`` is ``n_events``, ``amount_sum`` or ``ones``;
        ``symmetric`` adds the transpose."""
        import scipy.sparse as sp

        w = {"n_events": self.n_events, "amount_sum": self.amount_sum, "ones": np.ones(self.n_edges)}.get(weight)
        if w is None:
            raise ValueError("weight must be 'n_events', 'amount_sum' or 'ones'")
        n = self.n_nodes
        m = sp.csr_matrix((w.astype("float64"), (self.edge_src, self.edge_dst)), shape=(n, n))
        return m + m.T if symmetric else m

    def to_pyg(self) -> Any:
        """A ``torch_geometric.data.Data`` (optional: needs PyTorch Geometric; the core install does not).

        ``x`` is the one-hot node type, ``edge_index`` the directed edges and ``edge_attr`` holds n_events, amount_sum, first_seen
        and last_seen. Raises ImportError with install advice when the library is missing.
        """
        try:
            torch = importlib.import_module("torch")
            data = importlib.import_module("torch_geometric.data")
        except ImportError as exc:
            raise ImportError("to_pyg needs PyTorch and PyTorch Geometric (CPU builds): install the graph extra") from exc
        x = np.eye(len(NODE_TYPES), dtype="float32")[self.node_type.astype("int64")]  # pragma: no cover
        attr = np.stack([self.n_events, self.amount_sum, self.first_seen, self.last_seen], axis=1).astype(
            "float32"
        )  # pragma: no cover
        return data.Data(  # pragma: no cover
            x=torch.as_tensor(x),
            edge_index=torch.as_tensor(np.stack([self.edge_src, self.edge_dst])),
            edge_attr=torch.as_tensor(attr),
        )
