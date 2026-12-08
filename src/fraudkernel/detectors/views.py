"""Building detector views from a benchmark task, and the leakage rule that guards them.

The rule: a view holds ``event_id`` and the observable ``FEATURE_COLUMNS`` and nothing else. A detector that lists a
truth column or a label-process column in ``Requirements.columns`` (or any column the schema does not know) is refused with
:class:`LeakageError` before any data is built.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS, IDENTIFIER_COLUMNS, LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS
from ..graph import GraphIndex, GraphView
from ..schema import Requirements
from ..seq import SequenceView
from .base import LeakageError, ScoreView, TrainView

__all__ = ["build_score_view", "build_train_view", "build_views", "check_requirements"]

_VIEW_COLUMNS = [*IDENTIFIER_COLUMNS, *FEATURE_COLUMNS]


def check_requirements(req: Requirements) -> None:
    """Raise :class:`LeakageError` naming every requested column that is a truth, label-process or unknown column."""
    leaks = [c for c in req.columns if c in TRUTH_COLUMNS or c in LABEL_PROCESS_COLUMNS]
    unknown = [c for c in req.columns if c not in _VIEW_COLUMNS and c not in leaks]
    problems = []
    if leaks:
        problems.append(f"column(s) {leaks} would leak the label (truth or label-process columns are never shown)")
    if unknown:
        problems.append(f"unknown column(s) {unknown}; a view holds only event_id and the observable FEATURE_COLUMNS")
    if problems:
        raise LeakageError("detector requirements refused: " + "; ".join(problems))


def _observable(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _VIEW_COLUMNS if c not in df.columns]
    if missing:
        raise LeakageError(f"frame is missing observable columns {missing}")
    return df[_VIEW_COLUMNS].reset_index(drop=True)


def _graph_and_sequences(
    events: pd.DataFrame, history: pd.DataFrame | None, req: Requirements, cutoff: float | None
) -> tuple[GraphView | None, SequenceView | None]:
    """Graph and sequence views for the rows of ``events``, answered from the universe ``history`` (default: ``events``).

    Every query of both views reads only universe events strictly earlier than the row asked about, so a universe that
    reaches past a row (a whole stream) never shows that row anything later. Rows are located by ``event_id``.
    """
    if not (req.graph or req.sequences):
        return None, None
    if history is None:
        universe, rows = events, np.arange(len(events), dtype="int64")
    else:
        universe = _observable(history)
        rows = pd.Index(universe["event_id"]).get_indexer(events["event_id"]).astype("int64")
        if (rows < 0).any():
            raise ValueError(f"history lacks {int((rows < 0).sum())} of the view's events (matched by event_id)")
    graph = GraphView(GraphIndex(universe), rows, cutoff=cutoff) if req.graph else None
    sequences = SequenceView(universe, rows=rows) if req.sequences else None
    return graph, sequences


def build_train_view(
    train: pd.DataFrame,
    req: Requirements,
    *,
    X: pd.DataFrame | None,
    cutoff: float,
    label_col: str = "label_as_of",
    history: pd.DataFrame | None = None,
) -> TrainView:
    """A :class:`TrainView` from a training frame (observable columns plus ``label_as_of``); extra columns are dropped.

    When ``req`` asks for a graph or sequences, ``history`` is the event universe they are answered from (observable
    columns and ``event_id``; default: the training frame itself). It must hold every training event.
    """
    check_requirements(req)
    labels = np.asarray(train[label_col]).astype(int)
    events = _observable(train)
    graph, sequences = _graph_and_sequences(events, history, req, cutoff)
    return TrainView(
        events=events,
        labels=labels,
        X=None if not req.features or X is None else X.reset_index(drop=True),
        cutoff=cutoff,
        graph=graph,
        sequences=sequences,
    )


def build_score_view(
    test: pd.DataFrame, req: Requirements, *, X: pd.DataFrame | None, history: pd.DataFrame | None = None
) -> ScoreView:
    """A :class:`ScoreView` from a test frame; only the observable columns are kept.

    ``history`` is the event universe the graph and sequence views are answered from (default: the test frame itself).
    It must hold every scored event; each row still sees only universe events strictly before its own time.
    """
    check_requirements(req)
    events = _observable(test)
    graph, sequences = _graph_and_sequences(events, history, req, None)
    return ScoreView(
        events=events, X=None if not req.features or X is None else X.reset_index(drop=True), graph=graph, sequences=sequences
    )


def build_views(task: Any, req: Requirements, **feature_kwargs: Any) -> tuple[TrainView, ScoreView]:
    """Both views for a benchmark task (``task.train``, ``task.test``, ``task.cutoff``, ``task.features(**kw)``).

    The leakage check runs first. Point-in-time features are built only when ``req.features`` is true.

    A graph or sequence requirement is answered per event. The training view's universe is the training frame (it never
    sees a test-window event); the scoring view's universe is the task's whole observable stream (``task.stream``, else
    ``task.frame``; a task with neither falls back to the test frame), so a scored event sees the earlier events a feature
    store would have, and nothing at or after its own time.
    """
    check_requirements(req)
    Xtr, Xte = task.features(**feature_kwargs) if req.features else (None, None)
    stream = None
    if req.graph or req.sequences:
        stream = getattr(task, "stream", None)
        if stream is None:
            stream = getattr(task, "frame", None)
    return (
        build_train_view(task.train, req, X=Xtr, cutoff=float(task.cutoff)),
        build_score_view(task.test, req, X=Xte, history=stream),
    )
