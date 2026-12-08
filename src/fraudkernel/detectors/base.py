"""Detector contract: the views a detector receives and the abstract class every detector implements.

A detector sees only what a team could see at decision time. Views carry ``event_id`` and the observable
``FEATURE_COLUMNS``; the training labels are the as-of-cutoff labels (``label_as_of``) and arrive separately as
``TrainView.labels``. Truth and label-process columns never enter a view (see :mod:`fraudkernel.detectors.views`).

A detector that requires a graph or sequences also receives ``graph`` (a :class:`~fraudkernel.graph.GraphView`) and
``sequences`` (a :class:`~fraudkernel.seq.SequenceView`). Both answer for the view's own rows and, for each row, read only
events strictly earlier than that row.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..graph import GraphView
from ..schema import Event, Requirements, Score
from ..schema.frames import events_to_frame
from ..seq import SequenceView

__all__ = ["BaseDetector", "LeakageError", "Paradigm", "ScoreView", "TrainView"]

Paradigm = Literal["tabular", "graph", "sequence", "rules", "anomaly"]
_STATE_FILE = "detector.json"


class LeakageError(ValueError):
    """A detector asked for a column that would leak the label (truth, label process) or that is not a known column."""


@dataclass(frozen=True)
class TrainView:
    """What a detector may fit on: observable events, the labels known at the cutoff, optional point-in-time features."""

    events: pd.DataFrame  # event_id + FEATURE_COLUMNS only
    labels: np.ndarray  # label_as_of: 0/1 per row of events (unarrived labels count as 0)
    X: pd.DataFrame | None  # point-in-time features aligned to events, or None when the detector does not use them
    cutoff: float  # seconds: no information after this time is in the view
    graph: GraphView | None = None  # per-event graph queries over the training events; set when the detector requires a graph
    sequences: SequenceView | None = None  # per-event histories over the training events; set when it requires sequences


@dataclass(frozen=True)
class ScoreView:
    """What a detector may score: observable events (no labels of any kind) and optional point-in-time features."""

    events: pd.DataFrame  # event_id + FEATURE_COLUMNS only
    X: pd.DataFrame | None
    graph: GraphView | None = None  # per-event graph queries as of each scored event (events strictly before it only)
    sequences: SequenceView | None = None  # per-event histories as of each scored event (events strictly before it only)


class BaseDetector(ABC):
    """One detector: ``fit`` on a :class:`TrainView`, ``score`` a :class:`ScoreView` (higher means riskier)."""

    name: str = "detector"
    paradigm: Paradigm = "tabular"
    requires: Requirements = Requirements()
    version: str = "1"

    @abstractmethod
    def fit(self, train: TrainView) -> BaseDetector:
        """Learn from ``train``; returns self."""

    @abstractmethod
    def score(self, batch: ScoreView) -> np.ndarray:
        """One risk score per row of ``batch.events``, in row order; higher means riskier."""

    def get_params(self) -> dict[str, Any]:
        """Constructor parameters as plain JSON values (what ``registry.get(name, **params)`` needs to rebuild this)."""
        return {}

    def score_one(self, event: Event, state: pd.DataFrame | None = None) -> Score:
        """Score one typed event. Slow default: builds a one-row view and calls :meth:`score`.

        ``state`` is the event's one-row point-in-time feature frame when the detector needs features; without it
        such a detector raises, because a lone event carries no history.
        """
        view = ScoreView(events=events_to_frame([event]), X=state)
        s = float(np.asarray(self.score(view), dtype="float64")[0])
        return Score(event_id=event.event_id, score=s, model_version=f"{self.name}-{self.version}")

    def explain(self, batch: ScoreView, top_k: int = 3) -> list[list[Any]]:
        """Not implemented on the base class. Use :func:`fraudkernel.explain.explain_detector` for LightGBM detectors.

        A detector that overrides this method turns on the benchmark's explanation metrics, so the shipped detectors leave
        it alone and the explain package offers the same answer as a function.
        """
        raise NotImplementedError("use fraudkernel.explain.explain_detector(detector, batch) for reason codes")

    def update(self, new: TrainView) -> BaseDetector:
        """Absorb new training data. The default refits from scratch on ``new``."""
        return self.fit(new)

    # -- persistence: a directory with detector.json (params, state) and optional model files; never pickle --------------

    def _get_state(self) -> dict[str, Any]:
        """JSON-able fitted state. Default: none."""
        return {}

    def _set_state(self, state: dict[str, Any]) -> None:  # noqa: B027
        """Restore what :meth:`_get_state` returned."""

    def _save_files(self, directory: Path) -> None:  # noqa: B027
        """Write model files next to detector.json. Default: none. Raise NotImplementedError when saving is unsupported."""

    def _load_files(self, directory: Path) -> None:  # noqa: B027
        """Read the model files written by :meth:`_save_files`."""

    def save(self, path: str | Path) -> Path:
        """Write this detector to the directory ``path``: ``detector.json`` (name, params, state) plus any model files."""
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        self._save_files(d)
        meta = {"format": 1, "name": self.name, "version": self.version, "params": self.get_params(), "state": self._get_state()}
        (d / _STATE_FILE).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return d

    @staticmethod
    def load(path: str | Path) -> BaseDetector:
        """Rebuild a detector written by :meth:`save`: constructs it from the registry, then restores its state."""
        from .registry import get

        d = Path(path)
        meta = json.loads((d / _STATE_FILE).read_text(encoding="utf-8"))
        det = get(meta["name"], **meta["params"])
        det._set_state(meta["state"])
        det._load_files(d)
        return det
