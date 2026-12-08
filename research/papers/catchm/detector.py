"""CATCHM (Van Belle, Baesens and De Weerdt): node embeddings of a card transaction graph feed a gradient-boosted head.

Written from the paper notes, never from the authors' code. The detector builds a graph of accounts, counterparties and
transactions from the training events, adds one artificial fraud node linked to the training transactions whose label had
arrived by the cutoff, learns DeepWalk embeddings (random walks read as sentences, nodes as words, skip-gram training), and trains
a LightGBM head on the transaction embeddings. A new transaction is embedded without retraining by pooling the embeddings of the
training transactions around its account and counterparty (Algorithm 1 of the paper, see :mod:`.pooling`).

Two choices that go beyond the paper's text, both recorded in README.md and paper.yaml:

* validation rows are embedded through the inductive path (the paper's graph contains its validation rows, which makes
  validation scores optimistic), so the head is stopped and its threshold chosen on rows that behave like test rows;
* the history indices are built once in `fit` (or loaded by `load`); `score` is sorted-key lookups plus one boosting prediction.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.schema import Requirements

from .deepwalk import PAPER_SETTINGS, build_csr, deepwalk  # noqa: F401 - build_csr re-exported for the tests
from .pooling import CASE_NAMES, Codes, PoolingIndex, build_graph, encode

__all__ = ["Detector"]

_INDEX_FILE = "index.npz"
_HEAD_FILE = "head.txt"


def _times(col: Any) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(col):
        return col.to_numpy("datetime64[ns]").astype("int64")
    return np.asarray(col, dtype="float64")


def _average_precision(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def _best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The probability cut that maximises F1 on (y, p); 0.5 when the rows hold no fraud."""
    if y.sum() == 0:
        return 0.5
    order = np.argsort(-p, kind="stable")
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum())
    return float(p[order][int(np.argmax(f1))])


@register("catchm")
class Detector(BaseDetector):
    """DeepWalk embeddings of the account, counterparty and transaction graph, pooled for new rows, scored by LightGBM.

    The defaults are a small setting that fits the 60 second contract check. The paper's settings are
    :meth:`paper_params`; `config.yaml` states the setting the benchmark run used.
    """

    name = "catchm"
    paradigm = "graph"
    requires = Requirements(features=False, graph=False, labels=True)
    version = "1"

    def __init__(
        self,
        walks_per_node: int = 2,
        walk_length: int = 16,
        dim: int = 16,
        window: int = 2,
        negatives: int = 3,
        lr: float = 0.05,
        batch: int = 2048,
        n_estimators: int = 100,
        early_stopping_rounds: int = 20,
        learning_rate: float = 0.05,
        colsample_bytree: float = 0.6,
        colsample_bynode: float = 0.9,
        subsample: float = 0.9,
        num_leaves: int = 31,
        validation_fraction: float = 0.2,
        refit_full: bool = True,
        unseen_mean: str = "transactions",
        num_threads: int = 1,
        seed: int = 0,
    ) -> None:
        if unseen_mean not in ("transactions", "all_nodes"):
            raise ValueError("unseen_mean must be 'transactions' or 'all_nodes'")
        self._params: dict[str, Any] = {
            "walks_per_node": walks_per_node, "walk_length": walk_length, "dim": dim, "window": window, "negatives": negatives,
            "lr": lr, "batch": batch, "n_estimators": n_estimators, "early_stopping_rounds": early_stopping_rounds,
            "learning_rate": learning_rate, "colsample_bytree": colsample_bytree, "colsample_bynode": colsample_bynode,
            "subsample": subsample, "num_leaves": num_leaves, "validation_fraction": validation_fraction,
            "refit_full": refit_full, "unseen_mean": unseen_mean, "num_threads": num_threads, "seed": seed,
        }  # fmt: skip
        self._index: PoolingIndex | None = None
        self._head: lgb.Booster | None = None
        self._info: dict[str, Any] = {}

    @staticmethod
    def paper_params() -> dict[str, int]:
        """The DeepWalk settings the paper states (walks per node, walk length, dimension, window)."""
        return dict(PAPER_SETTINGS)

    def get_params(self) -> dict[str, Any]:
        return dict(self._params)

    # -- fitting -------------------------------------------------------------------------------------------------------------

    def _embed_graph(self, codes: Codes, fraud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """DeepWalk on the graph of these events; returns the transaction embeddings and the fallback (graph mean) vector."""
        p = self._params
        indptr, indices, first_txn = build_graph(codes, fraud)
        emb = deepwalk(
            indptr, indices, walks_per_node=p["walks_per_node"], walk_length=p["walk_length"], dim=p["dim"], window=p["window"],
            negatives=p["negatives"], lr=p["lr"], batch=p["batch"], seed=p["seed"],
        )  # fmt: skip
        txn = emb[first_txn : first_txn + len(codes.account)]
        rows = txn if p["unseen_mean"] == "transactions" else emb
        return txn, rows.astype("float64").mean(axis=0)

    def _head_params(self) -> dict[str, Any]:
        p = self._params
        return {
            "objective": "binary", "learning_rate": p["learning_rate"], "num_leaves": p["num_leaves"],
            "feature_fraction": p["colsample_bytree"], "feature_fraction_bynode": p["colsample_bynode"],
            "bagging_fraction": p["subsample"], "bagging_freq": 1, "min_data_in_leaf": 20, "seed": p["seed"],
            "deterministic": True, "force_row_wise": True, "num_threads": p["num_threads"], "verbose": -1,
        }  # fmt: skip

    def _fit_head(
        self, x: np.ndarray, y: np.ndarray, rounds: int, valid: tuple[np.ndarray, np.ndarray] | None
    ) -> lgb.Booster | None:
        if y.sum() == 0 or y.sum() == len(y):
            return None  # a single-class fit has nothing to separate: score() returns zeros
        data = lgb.Dataset(x, label=y, free_raw_data=False)
        callbacks: list[Any] = [lgb.log_evaluation(0)]
        sets = []
        params = self._head_params()
        if valid is not None:
            params["metric"] = "average_precision"
            sets = [lgb.Dataset(valid[0], label=valid[1], reference=data)]
            callbacks.append(lgb.early_stopping(self._params["early_stopping_rounds"], verbose=False))
        return lgb.train(params, data, num_boost_round=rounds, valid_sets=sets, callbacks=callbacks)

    def fit(self, train: TrainView) -> BaseDetector:
        p = self._params
        ev = train.events
        times = _times(ev["event_time"])
        acct = ev["account_id"].to_numpy("int64")
        cp = ev["counterparty_id"].to_numpy("int64")
        y = np.asarray(train.labels).astype(int)
        n = len(ev)
        order = np.argsort(times, kind="stable")
        n_val = int(round(n * p["validation_fraction"]))
        use_val = n_val >= 10 and n - n_val >= 10
        fit_rows = np.sort(order[: n - n_val]) if use_val else np.arange(n)
        val_rows = np.sort(order[n - n_val :]) if use_val else np.empty(0, dtype="int64")

        # Stage 1: the graph holds only the fit split; the validation split is embedded through the inductive path.
        codes = encode(acct[fit_rows], cp[fit_rows])
        emb, fallback = self._embed_graph(codes, y[fit_rows])
        index = PoolingIndex.build(codes, times[fit_rows], emb, fallback)
        rounds = p["n_estimators"]
        info: dict[str, Any] = {"n_train": n, "n_fraud": int(y.sum()), "n_validation": int(len(val_rows)), "best_rounds": rounds,
                                "validation_pr_auc": None, "validation_threshold": 0.5}  # fmt: skip
        head = None
        if use_val:
            v_emb, _ = index.embed(acct[val_rows], cp[val_rows])
            yv = y[val_rows]
            has_val = 0 < yv.sum() < len(yv)
            head = self._fit_head(emb, y[fit_rows], rounds, (v_emb, yv) if has_val else None)
            if head is not None:
                if has_val and head.best_iteration > 0:
                    rounds = int(head.best_iteration)
                pv = head.predict(v_emb, num_iteration=rounds if has_val else None, num_threads=1)
                info["validation_pr_auc"] = _average_precision(yv, np.asarray(pv))
                info["validation_threshold"] = _best_f1_threshold(yv, np.asarray(pv))
                info["best_rounds"] = rounds
        else:
            head = self._fit_head(emb, y[fit_rows], rounds, None)

        # Stage 2: rebuild on every training row so the newest history is in the graph; the round count comes from stage 1.
        if use_val and p["refit_full"]:
            codes = encode(acct, cp)
            emb, fallback = self._embed_graph(codes, y)
            index = PoolingIndex.build(codes, times, emb, fallback)
            head = self._fit_head(emb, y, rounds, None)
        self._index, self._head, self._info = index, head, info
        return self

    # -- scoring -------------------------------------------------------------------------------------------------------------

    def _embed(self, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self._index is None:
            raise RuntimeError("the detector is not fitted")
        return self._index.embed(events["account_id"].to_numpy("int64"), events["counterparty_id"].to_numpy("int64"))

    def score(self, batch: ScoreView) -> np.ndarray:
        emb, _ = self._embed(batch.events)
        if self._head is None:
            return np.zeros(len(emb))
        return np.asarray(self._head.predict(emb, num_threads=1), dtype="float64")

    def case_shares(self, batch: ScoreView) -> dict[str, float]:
        """The share of rows each Algorithm 1 case embedded (the names are :data:`CASE_NAMES`)."""
        _, case = self._embed(batch.events)
        shares = {}
        for i, name in enumerate(CASE_NAMES):
            shares[name] = float((case == i).mean()) if len(case) else 0.0
        return shares

    # -- persistence: JSON state, one .npz of lookup tables, one boosting model as text --------------------------------------

    def _get_state(self) -> dict[str, Any]:
        return dict(self._info)

    def _set_state(self, state: dict[str, Any]) -> None:
        self._info = dict(state)

    def _save_files(self, directory: Path) -> None:
        if self._index is None:
            raise RuntimeError("the detector is not fitted")
        buf = io.BytesIO()
        np.savez(buf, **self._index.a)  # pyright: ignore[reportArgumentType]
        (directory / _INDEX_FILE).write_bytes(buf.getvalue())
        if self._head is not None:
            (directory / _HEAD_FILE).write_text(self._head.model_to_string(num_iteration=-1), encoding="utf-8")

    def _load_files(self, directory: Path) -> None:
        with np.load(directory / _INDEX_FILE, allow_pickle=False) as z:
            self._index = PoolingIndex({k: z[k] for k in z.files})
        head = directory / _HEAD_FILE
        self._head = lgb.Booster(model_str=head.read_text(encoding="utf-8")) if head.exists() else None
