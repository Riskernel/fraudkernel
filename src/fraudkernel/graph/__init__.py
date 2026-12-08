"""The entity graph as of a time, and per-event "as of this event" graph queries.

* :class:`EntityGraph`: ``EntityGraph.as_of(events, t)`` builds nodes and edges strictly before ``t``, as numpy arrays,
  with ``to_scipy()`` and (when PyTorch Geometric is installed) ``to_pyg()``.
* :class:`GraphIndex`: vectorised neighbourhood queries for every event of a stream, each answered from events strictly
  before it.
* :class:`GraphView`: a GraphIndex bound to a detector's rows (``TrainView.graph``, ``ScoreView.graph``).
"""

from __future__ import annotations

from ._core import NODE_TYPES, node_key
from .entity_graph import Adjacency, EntityGraph
from .index import EdgeStats, GraphIndex, GraphView, Neighbourhood
from .rings import RING_FEATURE_COLUMNS, RingMembership, RingResolver, ring_features
from .streaming import IncrementalRingTracker, RingParityReport, check_ring_parity

__all__ = [
    "NODE_TYPES",
    "RING_FEATURE_COLUMNS",
    "Adjacency",
    "EdgeStats",
    "EntityGraph",
    "GraphIndex",
    "GraphView",
    "IncrementalRingTracker",
    "Neighbourhood",
    "RingMembership",
    "RingParityReport",
    "RingResolver",
    "check_ring_parity",
    "node_key",
    "ring_features",
]
