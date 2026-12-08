"""Zero-hard-dependency ecosystem detector adapters and the built-in ``graph_ring_gbm`` detector.

Adapters wrap third-party libraries (scikit-learn, PyOD, River, XGBoost, CatBoost) behind the single
:class:`~fraudkernel.detectors.BaseDetector` contract without adding mandatory dependencies to the core wheel and
without ever using pickle.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..features.schema import to_seconds
from ..graph import GraphIndex, ring_features
from ..schema import Requirements
from .base import BaseDetector, Paradigm, ScoreView, TrainView
from .baselines import GradientBoosting
from .registry import register

__all__ = [
    "CatBoostDetector",
    "GraphRingGBMDetector",
    "PyODDetectorAdapter",
    "RiverStreamingAdapter",
    "SklearnDetectorAdapter",
    "XGBoostDetector",
]


def _fit_medians(X: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in X.columns:
        arr = pd.to_numeric(X[col], errors="coerce").to_numpy("float64")
        fin = arr[np.isfinite(arr)]
        out[str(col)] = float(np.median(fin)) if fin.size else 0.0
    return out


def _apply_medians(X: pd.DataFrame, columns: list[str], medians: dict[str, float], *, impute: bool) -> np.ndarray:
    aligned = X.reindex(columns=columns)
    arr = aligned.to_numpy("float64", copy=True)
    if impute:
        for j, col in enumerate(columns):
            bad = ~np.isfinite(arr[:, j])
            if bad.any():
                arr[bad, j] = medians.get(col, 0.0)
    return arr


class SklearnDetectorAdapter(BaseDetector):
    """Wrap any scikit-learn estimator or Pipeline as a :class:`BaseDetector`.

    Supports ``predict_proba``, ``decision_function`` or ``score_samples``. When ``supervised=False`` (unsupervised
    outlier estimators such as ``IsolationForest``, ``OneClassSVM`` or ``LocalOutlierFactor(novelty=True)`` where
    higher raw values mean more normal), both ``decision_function`` and ``score_samples`` are negated so higher scores
    always indicate higher fraud risk. NaN values are replaced with training-set column medians by default.
    """

    paradigm: Paradigm = "tabular"

    def __init__(
        self,
        estimator: Any,
        *,
        name: str | None = None,
        impute: bool = True,
        supervised: bool = True,
    ) -> None:
        self.estimator = estimator
        self.name = name or f"sklearn_{type(estimator).__name__.lower()}"
        self.impute = bool(impute)
        self.supervised = bool(supervised)
        self.paradigm = "tabular" if self.supervised else "anomaly"
        self.requires = Requirements(features=True, labels=self.supervised)
        self._columns: list[str] = []
        self._medians: dict[str, float] = {}
        self._constant: float | None = None

    def fit(self, train: TrainView) -> SklearnDetectorAdapter:
        """Fit the wrapped scikit-learn estimator on ``train.X`` (and ``train.labels`` when supervised)."""
        if train.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (TrainView.X is None)")
        self._columns = [str(c) for c in train.X.columns]
        self._medians = _fit_medians(train.X)
        mat = _apply_medians(train.X, self._columns, self._medians, impute=self.impute)
        if self.supervised:
            y = np.asarray(train.labels, dtype=int)
            uniq = np.unique(y)
            if uniq.size <= 1:
                self._constant = float(uniq[0]) if uniq.size else 0.0
                return self
            self._constant = None
            self.estimator.fit(mat, y)
        else:
            self._constant = None
            self.estimator.fit(mat)
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        """Return one finite risk score per row of ``batch.X`` (higher means riskier)."""
        if batch.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (ScoreView.X is None)")
        if not self._columns:
            raise RuntimeError("call fit first")
        if self._constant is not None:
            return np.full(len(batch.X), self._constant, dtype="float64")
        mat = _apply_medians(batch.X, self._columns, self._medians, impute=self.impute)
        if hasattr(self.estimator, "predict_proba"):
            proba = np.asarray(self.estimator.predict_proba(mat), dtype="float64")
            return proba[:, -1] if proba.ndim == 2 else proba
        if hasattr(self.estimator, "decision_function"):
            raw = np.asarray(self.estimator.decision_function(mat), dtype="float64")
            scores = raw[:, -1] if raw.ndim == 2 else raw
            return -scores if not self.supervised else scores
        if hasattr(self.estimator, "score_samples"):
            return -np.asarray(self.estimator.score_samples(mat), dtype="float64")
        raise TypeError(f"{type(self.estimator).__name__} must expose predict_proba, decision_function or score_samples")

    def _save_files(self, directory: Path) -> None:
        raise NotImplementedError("SklearnDetectorAdapter has no pickle-free on-disk format; refit or export weights explicitly")


class PyODDetectorAdapter(BaseDetector):
    """Wrap any PyOD-compatible outlier detector (``fit(X)`` + ``decision_function(X)``) as a :class:`BaseDetector`.

    Ignores labels, so it is unaffected by label delay. Works with any installed PyOD model or any duck-typed outlier
    detector exposing ``fit`` and ``decision_function``.
    """

    paradigm: Paradigm = "anomaly"
    requires: Requirements = Requirements(features=True, labels=False)

    def __init__(self, detector: Any, *, name: str | None = None, impute: bool = True) -> None:
        self.detector = detector
        self.name = name or f"pyod_{type(detector).__name__.lower()}"
        self.impute = bool(impute)
        self._columns: list[str] = []
        self._medians: dict[str, float] = {}

    @classmethod
    def from_name(cls, model_name: str, **params: Any) -> PyODDetectorAdapter:
        """Instantiate a PyOD detector by class name (for example ``'ECOD'``, ``'COPOD'``, ``'HBOS'``, ``'IForest'``)."""
        mod_name = f"pyod.models.{model_name.lower()}"
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            raise ImportError(f"PyOD model {model_name!r} requires pyod (pip install pyod); could not import {mod_name}") from exc
        klass = getattr(mod, model_name, None)
        if klass is None:
            raise ValueError(f"pyod module {mod_name!r} has no class {model_name!r}")
        return cls(klass(**params), name=f"pyod_{model_name.lower()}")

    def fit(self, train: TrainView) -> PyODDetectorAdapter:
        """Fit the wrapped outlier detector on ``train.X`` (labels are ignored)."""
        if train.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (TrainView.X is None)")
        self._columns = [str(c) for c in train.X.columns]
        self._medians = _fit_medians(train.X)
        mat = _apply_medians(train.X, self._columns, self._medians, impute=self.impute)
        self.detector.fit(mat)
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        """Outlier scores for ``batch.X`` (higher means more anomalous / riskier)."""
        if batch.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (ScoreView.X is None)")
        if not self._columns:
            raise RuntimeError("call fit first")
        mat = _apply_medians(batch.X, self._columns, self._medians, impute=self.impute)
        return np.asarray(self.detector.decision_function(mat), dtype="float64")

    def _save_files(self, directory: Path) -> None:
        raise NotImplementedError("PyODDetectorAdapter has no pickle-free on-disk format; refit instead")


def _row_to_feature_dict(row: np.ndarray, columns: list[str]) -> dict[str, float]:
    return {col: float(val) if np.isfinite(val) else 0.0 for col, val in zip(columns, row.tolist(), strict=True)}


class RiverStreamingAdapter(BaseDetector):
    """Wrap any River-compatible online learner (``learn_one`` + ``predict_proba_one`` / ``score_one``).

    Supports both standard :meth:`fit` on a :class:`TrainView` (replaying rows in strict chronological order) and
    delayed-label online replay via :meth:`fit_delayed_stream`, which buffers unlabelled feature rows and calls
    ``learn_one`` only once each event's ``label_time`` has arrived.
    """

    paradigm: Paradigm = "tabular"
    requires: Requirements = Requirements(features=True, labels=True)

    def __init__(self, model: Any, *, name: str | None = None, positive_label: Any = 1) -> None:
        self.model = model
        self.name = name or f"river_{type(model).__name__.lower()}"
        self.positive_label = positive_label
        self._columns: list[str] = []
        self.n_learned = 0

    def _score_dict(self, x: dict[str, float]) -> float:
        if hasattr(self.model, "predict_proba_one"):
            probs = self.model.predict_proba_one(x)
            if isinstance(probs, dict):
                return float(probs.get(self.positive_label, probs.get(True, 0.0)))
            return float(probs)
        if hasattr(self.model, "score_one"):
            return float(self.model.score_one(x))
        raise TypeError(f"{type(self.model).__name__} must expose predict_proba_one or score_one")

    def fit(self, train: TrainView) -> RiverStreamingAdapter:
        """Replay ``train`` in chronological ``event_time`` order and update the online learner."""
        if train.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (TrainView.X is None)")
        self._columns = [str(c) for c in train.X.columns]
        t = to_seconds(train.events["event_time"])
        order = np.argsort(t, kind="stable")
        mat = train.X.to_numpy("float64")[order]
        y = np.asarray(train.labels, dtype=int)[order]
        for row, yi in zip(mat, y.tolist(), strict=True):
            self.model.learn_one(_row_to_feature_dict(row, self._columns), yi)
            self.n_learned += 1
        return self

    def fit_delayed_stream(
        self,
        events: pd.DataFrame,
        X: pd.DataFrame,
        *,
        cutoff: float | None = None,
    ) -> np.ndarray:
        """Prequential delayed-label streaming pass: score each event at arrival, learn only when ``label_time`` arrives.

        Returns the prequential online risk score array aligned to ``events.index``. Events with no arrived label before
        the end of the stream (or after ``cutoff``) are never learned from.
        """
        if len(events) != len(X):
            raise ValueError("events and X must have the same length")
        self._columns = [str(c) for c in X.columns]
        t = to_seconds(events["event_time"])
        order = np.argsort(t, kind="stable")
        mat = X.to_numpy("float64")

        has_label_cols = "observed_label" in events.columns and "label_time" in events.columns
        obs = (
            pd.to_numeric(events["observed_label"], errors="coerce").to_numpy("float64")
            if has_label_cols
            else np.full(len(events), np.nan)
        )
        if has_label_cols:
            not_na = events["label_time"].notna().to_numpy()
            lt = np.where(not_na, to_seconds(events["label_time"]), np.nan)
        else:
            lt = np.full(len(events), np.nan)

        # Schedule label arrivals strictly after their own event_time (and <= cutoff if given).
        arrivals: list[tuple[float, int, int]] = []
        for idx in order.tolist():
            if np.isfinite(lt[idx]) and np.isfinite(obs[idx]) and lt[idx] > t[idx]:
                if cutoff is None or lt[idx] <= cutoff:
                    arrivals.append((float(lt[idx]), idx, int(obs[idx])))
        arrivals.sort(key=lambda item: item[0])

        scores = np.zeros(len(events), dtype="float64")
        ai = 0
        for idx in order.tolist():
            et = float(t[idx])
            # Strictly earlier (< et) label arrivals only: same-timestamp labels never leak into scoring.
            while ai < len(arrivals) and arrivals[ai][0] < et:
                _, lab_idx, lab_y = arrivals[ai]
                self.model.learn_one(_row_to_feature_dict(mat[lab_idx], self._columns), lab_y)
                self.n_learned += 1
                ai += 1
            scores[idx] = self._score_dict(_row_to_feature_dict(mat[idx], self._columns))
        return scores

    def score(self, batch: ScoreView) -> np.ndarray:
        """Score ``batch.X`` without mutating model state."""
        if batch.X is None:
            raise ValueError(f"detector {self.name!r} needs point-in-time features (ScoreView.X is None)")
        if not self._columns:
            raise RuntimeError("call fit first")
        mat = batch.X.reindex(columns=self._columns).to_numpy("float64")
        return np.array([self._score_dict(_row_to_feature_dict(row, self._columns)) for row in mat], dtype="float64")

    def _save_files(self, directory: Path) -> None:
        raise NotImplementedError("RiverStreamingAdapter has no pickle-free on-disk format; refit instead")


class XGBoostDetector(BaseDetector):
    """Deterministic XGBoost detector with native JSON (non-pickle) persistence.

    Requires the optional ``xgboost`` package (``pip install xgboost``).
    """

    name: str = "xgboost"
    paradigm: Paradigm = "tabular"
    requires: Requirements = Requirements(features=True, labels=True)

    def __init__(
        self,
        *,
        seed: int = 0,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
    ) -> None:
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self._model: Any = None
        self._columns: list[str] = []
        self._constant: float | None = None

    def get_params(self) -> dict[str, Any]:
        """Constructor parameters as JSON-ready values."""
        return {
            "seed": self.seed,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
        }

    def fit(self, train: TrainView) -> XGBoostDetector:
        """Fit a deterministic single-threaded XGBClassifier on ``train.X`` and ``train.labels``."""
        if train.X is None:
            raise ValueError("XGBoostDetector needs point-in-time features (TrainView.X is None)")
        try:
            xgb = importlib.import_module("xgboost")
        except ImportError as exc:
            raise ImportError("XGBoostDetector requires xgboost (pip install xgboost)") from exc
        self._columns = [str(c) for c in train.X.columns]
        y = np.asarray(train.labels, dtype=int)
        if np.unique(y).size <= 1:
            self._constant = float(y[0]) if y.size else 0.0
            self._model = None
            return self
        self._constant = None
        model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.seed,
            n_jobs=1,
            tree_method="hist",
            eval_metric="logloss",
        )
        model.fit(train.X.to_numpy("float64"), y)
        self._model = model
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        """Predicted fraud probabilities for ``batch.X``."""
        if batch.X is None:
            raise ValueError("XGBoostDetector needs point-in-time features (ScoreView.X is None)")
        if not self._columns:
            raise RuntimeError("call fit first")
        if self._constant is not None:
            return np.full(len(batch.X), self._constant, dtype="float64")
        arr = batch.X.reindex(columns=self._columns).to_numpy("float64")
        return np.asarray(self._model.predict_proba(arr), dtype="float64")[:, 1]

    def _get_state(self) -> dict[str, Any]:
        return {"columns": self._columns, "constant": self._constant}

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state.get("columns", []))
        self._constant = state.get("constant")

    def _save_files(self, directory: Path) -> None:
        if self._constant is None and self._model is not None:
            self._model.save_model(str(directory / "xgb_model.json"))

    def _load_files(self, directory: Path) -> None:
        model_file = directory / "xgb_model.json"
        if self._constant is None and model_file.exists():
            xgb = importlib.import_module("xgboost")
            m = xgb.XGBClassifier()
            m.load_model(str(model_file))
            self._model = m


class CatBoostDetector(BaseDetector):
    """Deterministic CatBoost detector with native JSON (non-pickle) persistence.

    Requires the optional ``catboost`` package (``pip install catboost``).
    """

    name: str = "catboost"
    paradigm: Paradigm = "tabular"
    requires: Requirements = Requirements(features=True, labels=True)

    def __init__(
        self,
        *,
        seed: int = 0,
        iterations: int = 200,
        depth: int = 6,
        learning_rate: float = 0.05,
    ) -> None:
        self.seed = int(seed)
        self.iterations = int(iterations)
        self.depth = int(depth)
        self.learning_rate = float(learning_rate)
        self._model: Any = None
        self._columns: list[str] = []
        self._constant: float | None = None

    def get_params(self) -> dict[str, Any]:
        """Constructor parameters as JSON-ready values."""
        return {
            "seed": self.seed,
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
        }

    def fit(self, train: TrainView) -> CatBoostDetector:
        """Fit a deterministic single-threaded CatBoostClassifier on ``train.X`` and ``train.labels``."""
        if train.X is None:
            raise ValueError("CatBoostDetector needs point-in-time features (TrainView.X is None)")
        try:
            cb = importlib.import_module("catboost")
        except ImportError as exc:
            raise ImportError("CatBoostDetector requires catboost (pip install catboost)") from exc
        self._columns = [str(c) for c in train.X.columns]
        y = np.asarray(train.labels, dtype=int)
        if np.unique(y).size <= 1:
            self._constant = float(y[0]) if y.size else 0.0
            self._model = None
            return self
        self._constant = None
        model = cb.CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            random_seed=self.seed,
            thread_count=1,
            verbose=False,
        )
        model.fit(train.X.to_numpy("float64"), y)
        self._model = model
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        """Predicted fraud probabilities for ``batch.X``."""
        if batch.X is None:
            raise ValueError("CatBoostDetector needs point-in-time features (ScoreView.X is None)")
        if not self._columns:
            raise RuntimeError("call fit first")
        if self._constant is not None:
            return np.full(len(batch.X), self._constant, dtype="float64")
        arr = batch.X.reindex(columns=self._columns).to_numpy("float64")
        return np.asarray(self._model.predict_proba(arr), dtype="float64")[:, 1]

    def _get_state(self) -> dict[str, Any]:
        return {"columns": self._columns, "constant": self._constant}

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state.get("columns", []))
        self._constant = state.get("constant")

    def _save_files(self, directory: Path) -> None:
        if self._constant is None and self._model is not None:
            self._model.save_model(str(directory / "catboost_model.json"), format="json")

    def _load_files(self, directory: Path) -> None:
        model_file = directory / "catboost_model.json"
        if self._constant is None and model_file.exists():
            cb = importlib.import_module("catboost")
            m = cb.CatBoostClassifier()
            m.load_model(str(model_file), format="json")
            self._model = m


class GraphRingGBMDetector(BaseDetector):
    """Built-in hybrid graph + tabular detector combining point-in-time features with point-in-time ring features.

    Augments ``view.X`` with :func:`fraudkernel.graph.ring_features` computed strictly before each event from
    ``view.graph`` (never reading future events or test labels) and fits a deterministic gradient boosting model.
    Saves purely as LightGBM text plus JSON (never pickle).
    """

    name: str = "graph_ring_gbm"
    paradigm: Paradigm = "graph"
    requires: Requirements = Requirements(features=True, graph=True, labels=True)
    version: str = "1"

    def __init__(
        self,
        *,
        seed: int = 0,
        n_estimators: int = 200,
        max_entity_degree: int = 50,
    ) -> None:
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_entity_degree = int(max_entity_degree)
        self._gbm = GradientBoosting(seed=self.seed, n_estimators=self.n_estimators)
        self._columns: list[str] = []

    def get_params(self) -> dict[str, Any]:
        """Constructor parameters as JSON-ready values."""
        return {
            "seed": self.seed,
            "n_estimators": self.n_estimators,
            "max_entity_degree": self.max_entity_degree,
        }

    def _augment(self, events: pd.DataFrame, X: pd.DataFrame | None, graph: Any) -> pd.DataFrame:
        if X is None:
            raise ValueError("graph_ring_gbm needs point-in-time features (X is None)")
        if graph is not None and hasattr(graph, "index") and hasattr(graph, "rows"):
            rf_all = ring_features(graph.index.events, graph.index, max_entity_degree=self.max_entity_degree)
            rf = rf_all.iloc[graph.rows].reset_index(drop=True)
        else:
            idx = GraphIndex(events)
            rf = ring_features(events, idx, max_entity_degree=self.max_entity_degree).reset_index(drop=True)
        base = X.reset_index(drop=True)
        extra_cols = [c for c in rf.columns if c not in base.columns]
        return pd.concat([base, rf[extra_cols]], axis=1)

    def fit(self, train: TrainView) -> GraphRingGBMDetector:
        """Fit on combined point-in-time tabular and graph ring features."""
        combined = self._augment(train.events, train.X, train.graph)
        self._columns = [str(c) for c in combined.columns]
        self._gbm.fit(combined, train.labels)
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        """Score ``batch`` using combined point-in-time tabular and graph ring features."""
        if not self._columns:
            raise RuntimeError("call fit first")
        combined = self._augment(batch.events, batch.X, batch.graph).reindex(columns=self._columns)
        return np.asarray(self._gbm.score(combined), dtype="float64")

    def _get_state(self) -> dict[str, Any]:
        return {"columns": self._columns}

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state.get("columns", []))

    def _save_files(self, directory: Path) -> None:
        self._gbm.save_model(directory)
        (directory / "ring_gbm_meta.json").write_text(
            json.dumps({"columns": self._columns}, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _load_files(self, directory: Path) -> None:
        self._gbm.load_model(directory)
        meta_path = directory / "ring_gbm_meta.json"
        if meta_path.exists():
            self._columns = list(json.loads(meta_path.read_text(encoding="utf-8")).get("columns", []))


register("graph_ring_gbm")(GraphRingGBMDetector)
