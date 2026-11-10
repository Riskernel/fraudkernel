"""Three reference detectors with one interface: ``fit(X, y)`` and ``score(X) -> ndarray``.

Higher score = more suspicious. All are deterministic given their seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def _fill(X: pd.DataFrame) -> np.ndarray:
    return X.fillna(-1.0).to_numpy("float64")


class HandRules:
    """A hand-written rule engine, the thing most fraud teams start with.

    Thresholds are illustrative round numbers, not tuned on any data. Score = weighted
    count of rules hit; ties break toward larger amounts. Not fitted.
    """

    name = "hand_rules"

    def __init__(self, velocity_1h: float = 5, big_amount: float = 1000, fan_in: float = 3, jump: float = 5):
        self.velocity_1h, self.big_amount, self.fan_in, self.jump = velocity_1h, big_amount, fan_in, jump

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> HandRules:
        """Learn from the training rows (labels are ignored by this baseline)."""
        return self

    @staticmethod
    def _cols(X: pd.DataFrame, suffix: str) -> pd.DataFrame:
        return X[[c for c in X.columns if c.endswith(suffix)]]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Risk score per row of ``X``; higher means riskier."""
        s = np.zeros(len(X))
        vel = self._cols(X, "_cnt_1h")
        if vel.shape[1]:
            s += (vel.max(axis=1).fillna(0) >= self.velocity_1h).to_numpy()
        newc = self._cols(X, "_n_prior")
        if newc.shape[1] and "amount" in X:
            s += ((X["amount"] >= self.big_amount) & (newc.min(axis=1).fillna(1) < 1)).to_numpy()
        fan = X[[c for c in X.columns if "_distinct_" in c]]
        if fan.shape[1]:
            s += (fan.max(axis=1).fillna(0) >= self.fan_in).to_numpy()
        ratio = self._cols(X, "_amt_ratio")
        if ratio.shape[1]:
            s += (ratio.max(axis=1).fillna(0) >= self.jump).to_numpy()
        known = self._cols(X, "_known_fraud")
        if known.shape[1]:
            s += 2.0 * (known.max(axis=1).fillna(0) >= 1).to_numpy()
        tie = X["log_amount"].to_numpy() * 1e-3 if "log_amount" in X else 0.0
        return s + tie


class GradientBoosting:
    """LightGBM when installed (``pip install fraudkernel[ml]``), else scikit-learn's HistGradientBoosting."""

    name = "gradient_boosting"

    def __init__(self, seed: int = 0, n_estimators: int = 200):
        self.seed, self.n_estimators = seed, n_estimators
        self.model = None
        self._keep: list | None = None

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> GradientBoosting:
        """Fit the model on features ``X`` and 0/1 labels ``y``; returns self."""
        y = np.asarray(y).astype(int)
        try:
            from lightgbm import LGBMClassifier  # pyright: ignore[reportMissingImports]

            self.model = LGBMClassifier(
                n_estimators=self.n_estimators,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.seed,
                n_jobs=1,
                deterministic=True,
                force_row_wise=True,
                verbose=-1,
            )
            self.model.fit(X.to_numpy("float64"), y)
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            # Columns that are all-NaN in the training rows carry no signal, and some
            # scikit-learn/numpy combinations fail while binning them; drop them here
            # and in score() so the fallback matches LightGBM, which ignores them.
            self._keep = [c for c in X.columns if bool(X[c].notna().any())] or list(X.columns[:1])
            self.model = HistGradientBoostingClassifier(max_iter=self.n_estimators, learning_rate=0.05, random_state=self.seed)
            self.model.fit(X[self._keep].to_numpy("float64"), y)
        self._constant = None if len(np.unique(y)) > 1 else float(y[0]) if len(y) else 0.0
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Risk score per row of ``X``; higher means riskier."""
        if self.model is None:
            raise RuntimeError("call fit first")
        if self._constant is not None:  # single-class training set: nothing learned
            return np.full(len(X), self._constant)
        Xs = X if self._keep is None else X[self._keep]
        return np.asarray(self.model.predict_proba(Xs.to_numpy("float64")))[:, 1]


class GradientBoostingRaw(GradientBoosting):
    """The same gradient boosting on the raw observable columns only: no rolling windows, no velocity, no label feature.

    Used next to :class:`GradientBoosting` so a protocol gap is never reported from one feature set alone. It keeps
    ``amount``, ``geo_km``, ``session_sec``, ``category``, ``legacy_score``, the integer-coded ``event_type`` and
    ``counterparty_type`` and the ``rail_*`` indicators from a ``build_features(..., include_raw=True)`` frame.
    """

    name = "gradient_boosting_raw"
    RAW = ("amount", "geo_km", "session_sec", "category", "legacy_score", "event_type_code", "counterparty_type_code")

    def _raw(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[[c for c in X.columns if c in self.RAW or c.startswith("rail_")]]

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> GradientBoostingRaw:
        """Fit on the raw columns of ``X``; returns self."""
        super().fit(self._raw(X), y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Risk score per row of ``X`` from its raw columns."""
        return super().score(self._raw(X))


class IsolationForestBaseline:
    """Unsupervised anomaly score (Liu et al. 2008); ignores labels, so it also ignores label delay."""

    name = "isolation_forest"

    def __init__(self, seed: int = 0, n_estimators: int = 200):
        self.seed, self.n_estimators = seed, n_estimators
        self.model = None

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> IsolationForestBaseline:
        """Learn from the training rows (labels are ignored by this baseline)."""
        from sklearn.ensemble import IsolationForest

        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1)
        self.model.fit(_fill(X))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Risk score per row of ``X``; higher means riskier."""
        if self.model is None:
            raise RuntimeError("call fit first")
        return -self.model.score_samples(_fill(X))


def default_baselines() -> list[type]:
    """The three baselines used in the score table: hand rules, gradient boosting, isolation forest."""
    return [HandRules, GradientBoosting, IsolationForestBaseline]
