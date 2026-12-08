"""__ID__: starter detector. Replace the body of `fit` and `score` with the paper's method, written from the paper.

The contract (`fraudkernel papers check __ID__` runs it): the class is called `Detector`, it is registered under the folder
name, `fit` returns self, `score` returns one finite number per row (higher means riskier), the same input gives the same
scores, and `save` then `BaseDetector.load` gives the same scores. Save only JSON, text, .npz or .safetensors files.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.schema import Requirements


@register("__ID__")
class Detector(BaseDetector):
    """A class-mean discriminant on the point-in-time features: it shows the shape of a detector and nothing more."""

    name = "__ID__"
    paradigm = "__CLASS_PARADIGM__"  # type: ignore[assignment]
    requires = Requirements(features=True, labels=True)
    version = "1"

    def __init__(self) -> None:
        self._columns: list[str] = []
        self._centre = np.zeros(0)
        self._scale = np.ones(0)
        self._weight = np.zeros(0)

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        frame = X.reindex(columns=self._columns)
        return frame.to_numpy(dtype="float64", na_value=np.nan)

    def fit(self, train: TrainView) -> BaseDetector:
        if train.X is None:
            raise ValueError("this detector needs the point-in-time features")
        self._columns = [str(c) for c in train.X.columns]
        raw = train.X.to_numpy(dtype="float64", na_value=np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-missing column has no median; it is filled with 0 below
            centre = np.nanmedian(raw, axis=0)
        self._centre = np.where(np.isfinite(centre), centre, 0.0)
        filled = np.where(np.isnan(raw), self._centre, raw)
        sd = filled.std(axis=0)
        self._scale = np.where(sd > 0, sd, 1.0)
        z = (filled - self._centre) / self._scale
        y = np.asarray(train.labels).astype(bool)
        if y.any() and (~y).any():
            self._weight = z[y].mean(axis=0) - z[~y].mean(axis=0)  # fraud mean minus legitimate mean, in standard units
        else:
            self._weight = np.zeros(z.shape[1])  # a single-class fit has nothing to separate
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        if batch.X is None:
            raise ValueError("this detector needs the point-in-time features")
        raw = self._matrix(batch.X)
        filled = np.where(np.isnan(raw), self._centre, raw)
        return ((filled - self._centre) / self._scale) @ self._weight

    def _get_state(self) -> dict[str, Any]:
        return {
            "columns": self._columns,
            "centre": self._centre.tolist(),
            "scale": self._scale.tolist(),
            "weight": self._weight.tolist(),
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state["columns"])
        self._centre = np.asarray(state["centre"], dtype="float64")
        self._scale = np.asarray(state["scale"], dtype="float64")
        self._weight = np.asarray(state["weight"], dtype="float64")
