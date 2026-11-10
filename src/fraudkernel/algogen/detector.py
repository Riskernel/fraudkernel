"""A small seeded detector used by recipe R6 (held branch), and the adapter for your own.

The detector is gradient boosting on the point-in-time features, trained only on the labels that had
arrived by the cutoff. It uses scikit-learn's booster directly (never the optional LightGBM one), so the
numbers in a stored notebook do not change with which extras a machine has installed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from fraudkernel.eval.splits import honest_split
from fraudkernel.features import build_features

# A small booster on tens of thousands of rows does not need dozens of threads, and on a busy machine
# the spin-waiting makes it many times slower. Results do not depend on the thread count.
THREADS = 4


@dataclass
class FittedDetector:
    """A seeded gradient-boosting detector trained on the visible labels of one world's training window."""

    model: HistGradientBoostingClassifier
    columns: tuple[str, ...]  # feature columns, in fit order
    cutoff_s: float  # seconds since 1970; the test window is t >= cutoff_s
    name: str = "gradient_boosting"

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Score every row of ``frame``. A frame that lacks a fitted feature column raises ``ValueError``."""
        feats = build_features(frame)
        missing = [c for c in self.columns if c not in feats.columns]
        if missing:
            raise ValueError(f"frame lacks fitted feature columns {missing[:5]}")
        with threadpool_limits(limits=THREADS):
            return self.model.predict_proba(feats[list(self.columns)].to_numpy("float64"))[:, 1]


def fit_detector(df: pd.DataFrame, *, seed: int = 0, train_frac: float = 0.6) -> FittedDetector:
    """Train on the past of ``df``: events before the cutoff, with only the labels that had arrived by then."""
    split = honest_split(df, train_frac=train_frac)
    feats = build_features(df)
    train = feats.iloc[split.train_idx]
    # A column with no observed value in the training window can never carry a split; drop it here and at
    # scoring time. scikit-learn 1.9 no longer survives binning such a column ("window shape cannot be
    # larger than input array shape"); the fitted trees are the same without it.
    cols = tuple(c for c in feats.columns if train[c].notna().any())
    x = train[list(cols)].to_numpy("float64")
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    with threadpool_limits(limits=THREADS):
        model.fit(x, split.y_train)
    assert split.cutoff is not None
    return FittedDetector(model=model, columns=cols, cutoff_s=float(split.cutoff))


@dataclass
class WrappedDetector:
    """Adapter that gives any scoring function the detector shape R6 expects."""

    score_fn: Callable[[pd.DataFrame], Any]
    cutoff_s: float
    name: str = "user_detector"

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.score_fn(frame), dtype="float64")


def wrap_detector(score_fn: Callable[[pd.DataFrame], Any], cutoff_s: float, name: str = "user_detector") -> WrappedDetector:
    """Plug your own model in: ``score_fn(frame)`` returns one score per row; ``cutoff_s`` is when it was trained."""
    return WrappedDetector(score_fn, float(cutoff_s), name)
