"""Reference detectors: hand rules, gradient boosting (untuned, tuned, raw columns) and IsolationForest.

The model classes keep their ``fit(X, y)`` / ``score(X) -> ndarray`` API (higher score = more suspicious, deterministic given
the seed). At the bottom of this module they are registered by name through
:class:`fraudkernel.detectors.adapter.FitScoreAdapter`: ``hand_rules``, ``gradient_boosting``,
``gradient_boosting_tuned``, ``gradient_boosting_raw``, ``isolation_forest``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..schema import Requirements
from .adapter import FitScoreAdapter
from .registry import register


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
        self.model: Any = None
        self._keep: list | None = None
        self._constant: float | None = None

    # Model settings, one place so a subclass changes settings and nothing else. ``GradientBoosting`` is the untuned
    # reference: LightGBM defaults for leaf size and sampling, 200 trees at learning rate 0.05, 31 leaves.
    def _lgbm_params(self) -> dict:
        return {"n_estimators": self.n_estimators, "learning_rate": 0.05, "num_leaves": 31}

    def _hgb_params(self) -> dict:
        return {"max_iter": self.n_estimators, "learning_rate": 0.05}

    def fit(self, X: pd.DataFrame, y: ArrayLike) -> GradientBoosting:
        """Fit the model on features ``X`` and 0/1 labels ``y``; returns self."""
        y = np.asarray(y).astype(int)
        try:
            from lightgbm import LGBMClassifier  # pyright: ignore[reportMissingImports]

            self.model = LGBMClassifier(
                **self._lgbm_params(),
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
            self.model = HistGradientBoostingClassifier(**self._hgb_params(), random_state=self.seed)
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

    def save_model(self, directory: str | Path) -> None:
        """Write the fitted LightGBM model as text (``model.txt``) and its small state as JSON (``gb_state.json``).

        Raises ``NotImplementedError`` for the scikit-learn fallback: it has no safe on-disk format here, and models are
        never pickled.
        """
        if self.model is None:
            raise RuntimeError("call fit first")
        if self._keep is not None or not hasattr(self.model, "booster_"):
            raise NotImplementedError("saving needs LightGBM (the scikit-learn fallback has no pickle-free format)")
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(str(d / "model.txt"))
        (d / "gb_state.json").write_text(json.dumps({"constant": self._constant}), encoding="utf-8")

    def load_model(self, directory: str | Path) -> None:
        """Restore a model written by :meth:`save_model`; scores are identical to the saved model's."""
        import lightgbm as lgb  # pyright: ignore[reportMissingImports]

        d = Path(directory)
        state = json.loads((d / "gb_state.json").read_text(encoding="utf-8"))
        self.model = _BoosterProba(lgb.Booster(model_file=str(d / "model.txt")))
        self._keep = None
        self._constant = state["constant"]


class _BoosterProba:
    """Gives a loaded LightGBM Booster the ``predict_proba`` shape that :meth:`GradientBoosting.score` reads."""

    def __init__(self, booster: Any) -> None:
        self.booster = booster

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Two columns, P(class 0) and P(class 1), like scikit-learn."""
        p = np.asarray(self.booster.predict(X))
        return np.column_stack([1.0 - p, p])


class GradientBoostingTuned(GradientBoosting):
    """The same gradient boosting with settings chosen once for a world whose training labels are noisy and late.

    :class:`GradientBoosting` is deliberately the untuned reference (LightGBM's default 20-row leaves). When a large share
    of true fraud is still unlabelled at the cutoff, a 20-row leaf can memorise label holes, so a protocol gap measured
    with it may partly be a regularisation gap. This model closes that objection: ``min_child_samples=200`` (a leaf needs
    200 training rows), row ``subsample=0.8`` redrawn every tree (``subsample_freq=1``), ``colsample_bytree=0.8``,
    ``learning_rate=0.05`` and a fixed ``n_estimators=400``. The values were fixed in advance for that reason and are never
    tuned per seed, per scenario or on test rows. The tree count is fixed rather than early-stopped because early stopping
    needs a time-ordered hold-out, and this class does not receive times. Without LightGBM the scikit-learn fallback uses
    ``min_samples_leaf=200``, ``max_features=0.8`` where the installed version supports it, and the same rate and tree
    count; it has no row subsampling, so fallback numbers are not interchangeable with LightGBM numbers.
    """

    name = "gradient_boosting_tuned"

    def __init__(self, seed: int = 0, n_estimators: int = 400):
        super().__init__(seed=seed, n_estimators=n_estimators)

    def _lgbm_params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
        }

    def _hgb_params(self) -> dict:
        params: dict = {"max_iter": self.n_estimators, "learning_rate": 0.05, "min_samples_leaf": 200}
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier

            HistGradientBoostingClassifier(max_features=0.8)
            params["max_features"] = 0.8
        except TypeError:  # scikit-learn before 1.4 has no max_features
            pass
        return params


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


def _register(name: str, cls: type, paradigm: Any, *, labels: bool) -> None:
    requires = Requirements(features=True, labels=labels)

    def factory(**params: Any) -> FitScoreAdapter:
        return FitScoreAdapter(cls(**params), name=name, paradigm=paradigm, requires=requires)

    register(name, paradigm=paradigm, requires=requires)(factory)


_register("hand_rules", HandRules, "rules", labels=False)
_register("gradient_boosting", GradientBoosting, "tabular", labels=True)
_register("gradient_boosting_tuned", GradientBoostingTuned, "tabular", labels=True)
_register("gradient_boosting_raw", GradientBoostingRaw, "tabular", labels=True)
_register("isolation_forest", IsolationForestBaseline, "anomaly", labels=False)
