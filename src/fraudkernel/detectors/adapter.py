"""Wrap a plain ``fit(X, y)`` / ``score(X)`` model (today's baselines) as a :class:`BaseDetector`."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from ..schema import Requirements
from .base import BaseDetector, Paradigm, ScoreView, TrainView

__all__ = ["FitScoreAdapter"]


class FitScoreModel(Protocol):
    """The old baseline interface: fit on a feature frame and labels, score a feature frame."""

    def fit(self, X: pd.DataFrame, y: Any) -> Any:
        """Fit and return self."""
        ...

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """One score per row."""
        ...


class FitScoreAdapter(BaseDetector):
    """A detector built from any object with ``fit(X, y)`` and ``score(X)``; it reads ``view.X`` and ``train.labels``.

    Saving is delegated to the wrapped model's optional ``save_model(dir)`` and ``load_model(dir)``. A fitted model without
    them raises ``NotImplementedError`` (saving never falls back to pickle); an unfitted, stateless one saves its params only.
    """

    def __init__(
        self,
        inner: FitScoreModel,
        *,
        name: str | None = None,
        paradigm: Paradigm = "tabular",
        requires: Requirements | None = None,
    ) -> None:
        self.inner = inner
        self.name = name or getattr(inner, "name", type(inner).__name__)
        self.paradigm = paradigm
        self.requires = requires if requires is not None else Requirements()

    def fit(self, train: TrainView) -> FitScoreAdapter:
        """Fit the wrapped model on ``train.X`` and ``train.labels``."""
        if train.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (TrainView.X is None)")
        self.inner.fit(train.X, train.labels)
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        """Score ``batch.X`` with the wrapped model."""
        if batch.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (ScoreView.X is None)")
        return np.asarray(self.inner.score(batch.X))

    def get_params(self) -> dict[str, Any]:
        """The wrapped model's constructor arguments, read back from its attributes of the same names."""
        sig = inspect.signature(type(self.inner).__init__)
        return {p: getattr(self.inner, p) for p in sig.parameters if p != "self" and hasattr(self.inner, p)}

    def _save_files(self, directory: Path) -> None:
        hook = getattr(self.inner, "save_model", None)
        if hook is not None:
            hook(directory)
        elif getattr(self.inner, "model", None) is not None:
            raise NotImplementedError(
                f"detector {self.name!r} has no safe on-disk format yet (models are never pickled); refit it instead"
            )

    def _load_files(self, directory: Path) -> None:
        hook = getattr(self.inner, "load_model", None)
        if hook is not None:
            hook(directory)
