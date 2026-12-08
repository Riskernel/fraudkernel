"""APATE (Van Vlasselaer et al., 2015): intrinsic RFM features plus time-decayed network exposure, scored by a classifier.

Written from the paper's description. For each event the detector builds (1) RFM features over the earlier events of the
whole stream (see ``rfm.py``), and (2) up to nine exposure features, the account's, the counterparty's and the event's own
exposure to confirmed fraud at three decay settings (see ``exposure.py``). A gradient-boosted tree head turns them into a
fraud probability.

Exposure scores come from a snapshot (a graph of the last 1, 7 and 30 days with the fraud labels known at the snapshot
time). The views carry no label arrival time, so a fraud label counts as known ``label_lag_days`` after its event (an
assumption, 7 days by default). A window no longer than that lag can hold no seed, so its three columns would be zero on every
row: those windows are not features (with the default lag only the 30-day window is). A training row is scored against the
snapshot taken at the start of its own day, and a test row against one snapshot frozen at the training cutoff, built by the
same seed rule, so the head sees the same kind of value in both.

RFM at scoring time reads the stored history up to the cutoff plus the stream after it from the score view's graph universe
(the whole observable stream), so a row's features do not depend on which other rows are scored with it. A batch scored
without a graph view sees only the history and its own rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.graph._core import entity_keys, node_key
from fraudkernel.schema import Requirements

from .exposure import DAY_MS, ExposureSnapshot, build_snapshot, gamma_for_window
from .rfm import EventArrays, RfmIndex, feature_names, rail_codes

_PAPER_GAMMA_PER_DAY = (
    0.03 * 1440.0,
    0.004 * 24.0,
    0.0001,
)  # the printed values (per minute, per hour, per day) as per-day rates
_NET_NAMES = [f"{kind}_{who}" for kind in ("ST", "MT", "LT") for who in ("CCHScore", "MCScore", "TXScore")]
_RISK_NAMES = ["CategoryRiskLow", "CategoryRiskMid", "CategoryRiskHigh"]


def _arrays(events: pd.DataFrame) -> EventArrays:
    """The columns the detector reads, as arrays (an absent column becomes -1 or 0)."""
    n = len(events)
    ids = events["account_id"].to_numpy(dtype="int64")
    t_ms = events["event_time"].to_numpy(dtype="datetime64[ns]").astype("int64") // 1_000_000
    cat = events["category"].to_numpy(dtype="int64") if "category" in events.columns else np.full(n, -1, dtype="int64")
    if "rail" in events.columns:
        col = events["rail"]
        if isinstance(col.dtype, pd.CategoricalDtype):
            lut = np.append(rail_codes(np.asarray(col.cat.categories.astype(str))), -1)
            rail = lut[col.cat.codes.to_numpy()]
        else:
            rail = rail_codes(col.astype(str).to_numpy())
    else:
        rail = np.full(n, -1, dtype="int64")
    geo = events["geo_km"].to_numpy(dtype="float64") if "geo_km" in events.columns else np.zeros(n)
    return EventArrays(
        account=node_key("account", ids),
        counterparty=entity_keys(events, "counterparty"),
        category=cat,
        rail=rail,
        t_ms=t_ms,
        amount=events["amount"].to_numpy(dtype="float64"),
        geo_km=geo,
    )


def _category_buckets(category: np.ndarray, y: np.ndarray) -> dict[str, int]:
    """Risk bucket 0 (low), 1 (mid) or 2 (high) per category: terciles of the training fraud rate.

    Fewer than three categories: every category is mid.
    """
    cats = np.unique(category[category >= 0])
    if cats.size < 3:
        return {}
    rates = np.array([y[category == c].mean() for c in cats])
    rank = np.empty(cats.size, dtype="int64")
    rank[np.argsort(rates, kind="stable")] = np.arange(cats.size)
    return {str(int(c)): int(3 * r // cats.size) for c, r in zip(cats, rank, strict=False)}


@register("apate")
class Detector(BaseDetector):
    """RFM features plus decayed network exposure, scored by a gradient-boosted head (the paper's APATE)."""

    name = "apate"
    paradigm = "graph"
    requires = Requirements(features=False, labels=True, graph=True)
    version = "1"

    def __init__(
        self,
        pool_days: float = 14.0,
        label_lag_days: float = 7.0,
        windows_days: Any = (1.0, 7.0, 30.0),
        gamma_mode: str = "window",
        alpha: float = 0.85,
        max_iter: int = 50,
        tol: float = 1e-6,
        snapshot_hours: float = 24.0,
        use_rfm: bool = True,
        use_network: bool = True,
        n_trees: int = 300,
        learning_rate: float = 0.05,
        negative_ratio: float = 2.0,
        drop_recent_days: float | None = None,
        seed: int = 0,
    ) -> None:
        if gamma_mode not in ("window", "paper"):
            raise ValueError("gamma_mode must be 'window' or 'paper'")
        if not (use_rfm or use_network):
            raise ValueError("switch on at least one of use_rfm and use_network")
        self.pool_days = float(pool_days)
        self.label_lag_days = float(label_lag_days)
        self.windows_days = tuple(float(w) for w in windows_days)
        if len(self.windows_days) != 3:
            raise ValueError("windows_days needs three windows (short, medium, long term)")
        self.gamma_mode = gamma_mode
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.snapshot_hours = float(snapshot_hours)
        self.use_rfm = bool(use_rfm)
        self.use_network = bool(use_network)
        self.n_trees = int(n_trees)
        self.learning_rate = float(learning_rate)
        self.negative_ratio = float(negative_ratio)
        self.drop_recent_days = None if drop_recent_days is None else float(drop_recent_days)
        self.seed = int(seed)
        self._live = [k for k, w in enumerate(self.windows_days) if w > self.label_lag_days]
        if self.use_network and not self._live:
            raise ValueError(
                "no network window is longer than label_lag_days, so every exposure column would be zero: "
                "lengthen windows_days, shorten label_lag_days or set use_network=False"
            )
        self._fitted = False
        self._booster: Any = None
        self._constant = 0.0
        self._buckets: dict[str, int] = {}
        self._cutoff_ms = 0
        self._hist: EventArrays | None = None
        self._hist_y = np.zeros(0, dtype="int64")
        self._rfm: RfmIndex | None = None
        self._frozen: list[ExposureSnapshot] = []
        self._universe: tuple[Any, RfmIndex] | None = None  # (graph index, RFM index over history + post-cutoff stream)
        self._live_share: dict[str, float] = {}
        self._n_features = 0

    def get_params(self) -> dict[str, Any]:
        return {
            "pool_days": self.pool_days,
            "label_lag_days": self.label_lag_days,
            "windows_days": list(self.windows_days),
            "gamma_mode": self.gamma_mode,
            "alpha": self.alpha,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "snapshot_hours": self.snapshot_hours,
            "use_rfm": self.use_rfm,
            "use_network": self.use_network,
            "n_trees": self.n_trees,
            "learning_rate": self.learning_rate,
            "negative_ratio": self.negative_ratio,
            "drop_recent_days": self.drop_recent_days,
            "seed": self.seed,
        }

    @property
    def feature_names(self) -> list[str]:
        """Column names of the matrix the head sees."""
        names: list[str] = []
        if self.use_rfm:
            names += feature_names() + _RISK_NAMES
        if self.use_network:
            names += self._net_names()
        return names

    def _net_names(self) -> list[str]:
        """Exposure columns of the windows longer than the label lag, in window order (three per window)."""
        return [n for k in self._live for n in _NET_NAMES[3 * k : 3 * k + 3]]

    @property
    def network_live_share(self) -> dict[str, float]:
        """Share of the rows the head trained on where each exposure column is non-zero (set by ``fit``)."""
        return dict(self._live_share)

    # -- exposure ------------------------------------------------------------------------------------------------------

    def _gammas(self) -> list[float]:
        if self.gamma_mode == "paper":
            return list(_PAPER_GAMMA_PER_DAY)
        return [gamma_for_window(w) for w in self.windows_days]

    def _snapshot(self, arr: EventArrays, y: np.ndarray, s_ms: int, window_days: float, gamma: float) -> ExposureSnapshot:
        """Exposure on the events in [s - window, s) with the labels known at s (arr must be sorted by time)."""
        lo = int(np.searchsorted(arr.t_ms, s_ms - int(window_days * DAY_MS), side="left"))
        hi = int(np.searchsorted(arr.t_ms, s_ms, side="left"))
        t = arr.t_ms[lo:hi]
        lag = int(self.label_lag_days * DAY_MS)
        known = (y[lo:hi] == 1) & (t + lag <= s_ms)  # a label is known one lag after its event
        since = np.where(known, t + lag, -1)
        return build_snapshot(
            arr.account[lo:hi],
            arr.counterparty[lo:hi],
            t,
            since,
            s_ms,
            gamma,
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=self.tol,
        )

    def _freeze(self) -> None:
        """Rebuild the index and the three cutoff snapshots from the stored history."""
        hist = self._hist
        assert hist is not None
        self._rfm = RfmIndex(hist)
        self._universe = None
        gammas = self._gammas()
        self._frozen = [self._snapshot(hist, self._hist_y, self._cutoff_ms, self.windows_days[k], gammas[k]) for k in self._live]

    def _network_training(self, arr: EventArrays, y: np.ndarray, first_day: int) -> np.ndarray:
        """Exposure features per training row (three per live window), from the snapshot at the start of its day."""
        n = len(arr)
        net = np.zeros((n, 3 * len(self._live)))
        step = int(self.snapshot_hours * 3_600_000)
        anchor = (int(arr.t_ms[0]) // DAY_MS) * DAY_MS
        day = (arr.t_ms - anchor) // step
        gammas = self._gammas()
        for d in np.unique(day[day >= first_day]):
            lo = int(np.searchsorted(day, d, side="left"))
            hi = int(np.searchsorted(day, d, side="right"))
            s = anchor + int(d) * step
            for j, k in enumerate(self._live):
                snap = self._snapshot(arr, y, s, self.windows_days[k], gammas[k])
                net[lo:hi, 3 * j : 3 * j + 3] = snap.features(arr.account[lo:hi], arr.counterparty[lo:hi])
        return net

    # -- features and head -----------------------------------------------------------------------------------------------

    def _risk(self, category: np.ndarray) -> np.ndarray:
        bucket = np.ones(category.size, dtype="int64")
        for c, b in self._buckets.items():
            bucket[category == int(c)] = b
        return np.column_stack([(bucket == i).astype("float64") for i in range(3)])

    def _matrix(self, arr: EventArrays, rfm: np.ndarray | None, net: np.ndarray | None) -> np.ndarray:
        cols = []
        if self.use_rfm:
            assert rfm is not None
            cols += [rfm, self._risk(arr.category)]
        if self.use_network:
            assert net is not None
            cols.append(net)
        return np.hstack(cols)

    def fit(self, train: TrainView) -> BaseDetector:
        ev = train.events
        if len(ev) == 0:
            raise ValueError("cannot fit on an empty training view")
        arr = _arrays(ev)
        order = np.argsort(arr.t_ms, kind="stable")
        arr = arr.take(order)
        y = (np.asarray(train.labels).astype("int64") > 0).astype("int64")[order]
        self._cutoff_ms = max(int(round(float(train.cutoff) * 1000.0)), int(arr.t_ms[-1]) + 1)
        self._buckets = _category_buckets(arr.category, y)
        rfm = RfmIndex(None).features(arr) if self.use_rfm else None
        step = int(self.snapshot_hours * 3_600_000)
        first_day = int(np.ceil(self.pool_days * DAY_MS / step))
        net = self._network_training(arr, y, first_day) if self.use_network else None
        X = self._matrix(arr, rfm, net)
        self._n_features = int(X.shape[1])
        anchor = (int(arr.t_ms[0]) // DAY_MS) * DAY_MS
        drop = self.label_lag_days if self.drop_recent_days is None else self.drop_recent_days
        use = ((arr.t_ms - anchor) // step >= first_day) & (arr.t_ms < self._cutoff_ms - int(drop * DAY_MS))
        self._live_share = (
            {n: float((net[use][:, j] != 0.0).mean()) if use.any() else 0.0 for j, n in enumerate(self._net_names())}
            if net is not None
            else {}
        )
        self._fit_head(X[use], y[use])
        keep_from = self._cutoff_ms - int(max(max(self.windows_days), 7.0) * DAY_MS)
        keep = arr.t_ms >= keep_from
        self._hist = arr.take(np.flatnonzero(keep))
        self._hist_y = y[keep]
        self._freeze()
        self._fitted = True
        return self

    def _fit_head(self, X: np.ndarray, y: np.ndarray) -> None:
        n_pos = int(y.sum())
        n_neg = int(y.size - n_pos)
        self._booster = None
        self._constant = float(n_pos / y.size) if y.size else 0.0
        if n_pos == 0 or n_neg == 0:
            return  # a single-class training set has nothing to separate: a constant score
        try:
            import lightgbm as lgb  # pyright: ignore[reportMissingImports]
        except ImportError as exc:  # pragma: no cover
            raise ImportError("the apate detector needs lightgbm (pip install 'fraudkernel[ml]')") from exc
        params = {
            "objective": "binary",
            "learning_rate": self.learning_rate,
            "num_leaves": 31,
            "min_data_in_leaf": 10,
            "feature_fraction": 0.8,
            "bagging_freq": 1,
            "pos_bagging_fraction": 1.0,
            "neg_bagging_fraction": float(min(1.0, self.negative_ratio * n_pos / n_neg)),
            "seed": self.seed,
            "bagging_seed": self.seed,
            "feature_fraction_seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 2,
            "verbosity": -1,
        }
        booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=self.n_trees)
        self._booster = lgb.Booster(model_str=booster.model_to_string())  # the same object a loaded detector predicts from

    def score(self, batch: ScoreView) -> np.ndarray:
        if not self._fitted or self._rfm is None:
            raise RuntimeError("fit the detector (or load a saved one) before scoring")
        arr = _arrays(batch.events)
        if len(arr) == 0:
            return np.zeros(0)
        rfm = self._rfm_matrix(batch, arr) if self.use_rfm else None
        net = np.hstack([s.features(arr.account, arr.counterparty) for s in self._frozen]) if self.use_network else None
        X = self._matrix(arr, rfm, net)
        if self._booster is None:
            return np.full(len(arr), self._constant)
        return np.asarray(self._booster.predict(X), dtype="float64")

    def _rfm_matrix(self, batch: ScoreView, arr: EventArrays) -> np.ndarray:
        """RFM of the batch rows against every earlier event of the stream (the view's universe), else history plus the batch."""
        assert self._rfm is not None and self._hist is not None
        graph = batch.graph
        if graph is None:
            return self._rfm.features(arr)
        if self._universe is None or self._universe[0] is not graph.index:
            u = _arrays(graph.index.events)
            post = u.take(np.flatnonzero(u.t_ms >= self._cutoff_ms))  # the history holds everything before the cutoff
            h = self._hist
            both = EventArrays(*(np.concatenate([getattr(h, f), getattr(post, f)]) for f in h.__dataclass_fields__))
            self._universe = (graph.index, RfmIndex(both))
        return self._universe[1].features(arr, include_batch=False)

    # -- persistence: model.txt, history.npz and JSON; no pickle -------------------------------------------------------------

    def _get_state(self) -> dict[str, Any]:
        return {
            "fitted": self._fitted,
            "buckets": self._buckets,
            "cutoff_ms": self._cutoff_ms,
            "constant": self._constant,
            "n_features": self._n_features,
            "live_share": self._live_share,
            "has_booster": self._booster is not None,
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        self._fitted = bool(state["fitted"])
        self._buckets = {str(k): int(v) for k, v in state["buckets"].items()}
        self._cutoff_ms = int(state["cutoff_ms"])
        self._constant = float(state["constant"])
        self._n_features = int(state["n_features"])
        self._live_share = {str(k): float(v) for k, v in state.get("live_share", {}).items()}

    def _save_files(self, directory: Path) -> None:
        if not self._fitted or self._hist is None:
            raise RuntimeError("only a fitted detector can be saved")
        h = self._hist
        np.savez(
            directory / "history.npz",
            account=h.account,
            counterparty=h.counterparty,
            category=h.category,
            rail=h.rail,
            t_ms=h.t_ms,
            amount=h.amount,
            geo_km=h.geo_km,
            label=self._hist_y,
        )
        if self._booster is not None:
            (directory / "model.txt").write_text(self._booster.model_to_string(), encoding="utf-8")

    def _load_files(self, directory: Path) -> None:
        with np.load(directory / "history.npz") as z:
            self._hist = EventArrays(
                account=z["account"],
                counterparty=z["counterparty"],
                category=z["category"],
                rail=z["rail"],
                t_ms=z["t_ms"],
                amount=z["amount"],
                geo_km=z["geo_km"],
            )
            self._hist_y = z["label"]
        model = directory / "model.txt"
        if model.exists():
            import lightgbm as lgb  # pyright: ignore[reportMissingImports]

            self._booster = lgb.Booster(model_str=model.read_text(encoding="utf-8"))
        self._freeze()
