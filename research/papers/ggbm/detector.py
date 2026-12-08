"""ggbm: gradient-boosted trees over the paths of a graph, scored as a path-weighted average (Vandervorst et al., 2026).

The method, rebuilt from the paper's description. Every scored event is turned into a few path rows: the head account alone,
the head
account followed by an entity it links to (device, IP, counterparty), and that entity followed by another account that had
touched it.
One LightGBM model is trained on all path rows of the training events, each row weighted by its path probability (uniform here, so
the rows of one event weigh 1 together) and labelled with its event's label. An event's score is the weighted average of the
model's
probability over its paths. The graph is the point-in-time graph: a path only uses events strictly before the scored event.

Read the README for the choices where the paper is silent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.features.schema import to_seconds
from fraudkernel.graph import GraphIndex
from fraudkernel.schema import Requirements

from .paths import GRAPH_COLUMNS, PathSet, build_paths

_HISTORY_COLUMNS = ("event_time", "account_id", "device_id", "ip_id", "counterparty_id", "counterparty_type", "amount")
_MODEL_FILE = "model.txt"
_HISTORY_FILE = "history.npz"


def _latest_events(event_time: np.ndarray, fraction: float) -> np.ndarray:
    """True for the latest ``fraction`` of events by time (ties by position): the early-stopping validation set."""
    n_val = int(round(fraction * event_time.size))
    mask = np.zeros(event_time.size, dtype=bool)
    if n_val > 0:
        order = np.argsort(event_time, kind="stable")
        mask[order[event_time.size - n_val :]] = True
    return mask


@register("ggbm")
class Detector(BaseDetector):
    """Graph gradient boosting: LightGBM on path rows, probability-weighted sum over each event's paths."""

    name = "ggbm"
    paradigm = "graph"
    requires = Requirements(features=True, graph=True, labels=True)
    version = "1"

    def __init__(
        self,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        feature_fraction: float = 0.9,
        n_rounds: int = 500,
        patience: int = 10,
        max_paths_per_entity: int = 3,
        val_fraction: float = 0.15,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> None:
        self.num_leaves = int(num_leaves)
        self.learning_rate = float(learning_rate)
        self.feature_fraction = float(feature_fraction)
        self.n_rounds = int(n_rounds)
        self.patience = int(patience)
        self.max_paths_per_entity = int(max_paths_per_entity)
        self.val_fraction = float(val_fraction)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self._columns: list[str] = []
        self._booster: lgb.Booster | None = None
        self._index: GraphIndex | None = None  # the training-window history, built once at fit or load
        self._stats: dict[str, Any] = {}

    def get_params(self) -> dict[str, Any]:
        return {
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "feature_fraction": self.feature_fraction,
            "n_rounds": self.n_rounds,
            "patience": self.patience,
            "max_paths_per_entity": self.max_paths_per_entity,
            "val_fraction": self.val_fraction,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
        }

    # -- feature rows ---------------------------------------------------------------------------------------------------

    @property
    def feature_names(self) -> list[str]:
        """Column names of a path row: the head block, then the first-hop and second-hop blocks."""
        return [f"H:{c}" for c in self._columns] + list(GRAPH_COLUMNS)

    def _rows(self, events: pd.DataFrame, X: pd.DataFrame | None, index: GraphIndex) -> tuple[PathSet, np.ndarray]:
        if X is None:
            raise ValueError("ggbm needs the point-in-time features")
        ps = build_paths(index, events, self.max_paths_per_entity)
        head = X.reindex(columns=self._columns).to_numpy(dtype="float32", na_value=np.nan)
        out = np.empty((ps.event.size, head.shape[1] + ps.graph.shape[1]), dtype="float32")
        out[:, : head.shape[1]] = head[ps.event]
        out[:, head.shape[1] :] = ps.graph
        return ps, out

    def _history(self, batch: ScoreView) -> GraphIndex:
        if batch.graph is not None:
            return batch.graph.index
        if self._index is None:
            raise RuntimeError("fit or load the detector first")
        return self._index  # a lone event (no graph view): the training-window history, indexed once

    # -- fit and score --------------------------------------------------------------------------------------------------

    def fit(self, train: TrainView) -> BaseDetector:
        if train.X is None:
            raise ValueError("ggbm needs the point-in-time features")
        self._columns = [str(c) for c in train.X.columns]
        index = train.graph.index if train.graph is not None else GraphIndex(train.events)
        self._index = index
        y = np.asarray(train.labels).astype(int)
        ps, M = self._rows(train.events, train.X, index)
        w = ps.weights
        yrow = y[ps.event]
        self._stats = {"n_events": int(y.size), "n_paths": int(ps.event.size), "n_positive": int(y.sum())}
        if y.sum() == 0 or y.sum() == y.size:
            self._booster = None  # one class only: nothing to separate, every event scores 0
            return self
        # early stopping validates on the latest events by time (whole events, never single path rows)
        val_event = _latest_events(to_seconds(pd.Series(train.events["event_time"])), self.val_fraction)
        n_val = int(val_event.sum())
        in_val = val_event[ps.event]
        use_val = n_val > 0 and 0 < y[val_event].sum() < n_val and y[~val_event].sum() > 0
        params = {
            "objective": "binary",
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "feature_fraction": self.feature_fraction,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": self.n_jobs,
            "verbose": -1,
        }
        if use_val:
            dtr = lgb.Dataset(M[~in_val], yrow[~in_val], weight=w[~in_val], free_raw_data=True)
            dva = lgb.Dataset(M[in_val], yrow[in_val], weight=w[in_val], reference=dtr, free_raw_data=True)
            booster = lgb.train(
                params,
                dtr,
                num_boost_round=self.n_rounds,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(self.patience, verbose=False)],
            )
        else:
            booster = lgb.train(params, lgb.Dataset(M, yrow, weight=w), num_boost_round=self.n_rounds)
        self._booster = booster
        self._stats["n_trees"] = int(booster.current_iteration())
        self._stats["early_stopped_on_validation"] = bool(use_val)
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        n = len(batch.events)
        if self._booster is None:
            if self._index is None:
                raise RuntimeError("fit or load the detector first")
            return np.zeros(n, dtype="float64")
        ps, M = self._rows(batch.events, batch.X, self._history(batch))
        p = self._booster.predict(M, num_threads=self.n_jobs)
        return np.bincount(ps.event, weights=ps.weights * np.asarray(p), minlength=n)  # sum over paths of weight * probability

    # -- explanation ----------------------------------------------------------------------------------------------------

    def contributions(self, batch: ScoreView) -> pd.DataFrame:
        """Per-event feature contributions in log-odds: LightGBM's pred_contrib on every path row, weighted-averaged over paths.

        One row per event, one column per path-row feature plus ``bias``. The columns sum to the event's weighted mean raw score.
        """
        if self._booster is None:
            raise RuntimeError("no fitted model to explain (the training labels held a single class)")
        ps, M = self._rows(batch.events, batch.X, self._history(batch))
        c = np.asarray(self._booster.predict(M, pred_contrib=True, num_threads=self.n_jobs))
        agg = np.add.reduceat(c * ps.weights[:, None], ps.starts, axis=0)
        return pd.DataFrame(agg, columns=pd.Index([*self.feature_names, "bias"]))

    def explain(self, batch: ScoreView, top_k: int = 3) -> list[list[Any]]:
        """Reason codes per event: the names of the up to ``top_k`` features that pushed the score up most, strongest first.

        A name starts with its position: ``H:`` the scored event itself, ``N1:`` an entity one hop away, ``N2:`` an account
        two hops away.
        """
        if len(batch.events) == 0:
            return []
        c = self.contributions(batch).drop(columns="bias")
        values = c.to_numpy()
        names = np.asarray(c.columns)
        k = min(top_k, values.shape[1])
        top = np.argsort(-values, axis=1, kind="stable")[:, :k]
        return [[str(names[j]) for j in row if values[i, j] > 0] for i, row in enumerate(top)]

    # -- persistence (json, text and npz only) -------------------------------------------------------------------------------

    def _get_state(self) -> dict[str, Any]:
        return {"columns": self._columns, "has_model": self._booster is not None, "stats": self._stats}

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state["columns"])
        self._stats = dict(state["stats"])

    def _save_files(self, directory: Path) -> None:
        if self._index is not None:
            e = self._index.events
            ct = (
                e["counterparty_type"].astype(str).to_numpy(dtype="U16")
                if "counterparty_type" in e
                else np.full(len(e), "none", "U16")
            )
            cols: dict[str, Any] = {
                "event_time": np.asarray(e["event_time"]).astype("datetime64[ns]").astype("int64"),
                "amount": e["amount"].to_numpy(dtype="float64"),
                "counterparty_type": ct,
            }
            for c in ("account_id", "device_id", "ip_id", "counterparty_id"):
                cols[c] = e[c].to_numpy(dtype="int64") if c in e else np.full(len(e), -1, dtype="int64")
            np.savez_compressed(directory / _HISTORY_FILE, **cols)
        if self._booster is not None:
            (directory / _MODEL_FILE).write_text(self._booster.model_to_string(), encoding="utf-8")

    def _load_files(self, directory: Path) -> None:
        model = directory / _MODEL_FILE
        self._booster = lgb.Booster(model_str=model.read_text(encoding="utf-8")) if model.exists() else None
        hist = directory / _HISTORY_FILE
        if hist.exists():
            with np.load(hist) as z:
                frame = pd.DataFrame({c: z[c] for c in _HISTORY_COLUMNS})
            frame["event_time"] = pd.to_datetime(frame["event_time"].astype("int64"))
            self._index = GraphIndex(frame)  # built once, at load
