"""lebichot_cl: a dense network kept up to date with daily label-delayed updates (continual learning under drift).

Written from the method notes of Lebichot et al. (2024), never from the authors' code. The paper is an evaluation study:
one fixed dense network is wrapped by update strategies, and the strategies are compared on a stream whose labels arrive
7 days late. This detector exposes five of those strategies behind one parameter, `strategy`:

* `batch`     train once on the initial days, never update (the paper's "Batch").
* `retrain`   every update, retrain from scratch on the most recent labelled days, as many as the initial set ("Retr").
* `finetune`  every update, continue gradient steps on the newest labelled window, nothing against forgetting ("Incr").
* `frz`       train all layers on the initial days, afterwards update only the last layer ("Frz").
* `frze`      `n_members` such frozen-body networks with different seeds, outputs averaged ("FrzE", the paper's pick).

`fit` takes a training window that ends at the cutoff. It trains on the first `init_days` days, then replays the rest of
the window day by day: on day t it may train on day t - gap_days only (labels arrive late), exactly the paper's Fig. 1
protocol. `update` continues that replay on new labelled windows. `drift.py` builds the plasticity and stability matrix
and the regret measure from the model snapshots after each update. Training uses torch (CPU); scoring is plain numpy on
the saved weights, so scoring a loaded detector does not import torch (training and `update` do) and one-row scoring is fast.
Weights are saved as float64 .npz; for `retrain` the buffer of recent labelled days is saved with them, so `update` after a load
continues exactly like the in-memory detector.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.schema import Requirements

STRATEGIES = ("batch", "retrain", "finetune", "frz", "frze")
_DAY = 86400.0
_WEIGHTS = "weights.npz"
Layers = list[np.ndarray]  # W1, b1, W2, b2, ..., Wout (h, 1), bout (1,)


def _seconds(col: pd.Series) -> np.ndarray:
    """Event times as float seconds since the epoch, whether the column holds datetimes or numbers."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return ((pd.to_datetime(col) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype="float64")
    return col.to_numpy(dtype="float64")


def _init_member(rng: np.random.Generator, sizes: list[int]) -> Layers:
    layers: Layers = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        w = (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32).astype(np.float64)
        layers += [w, np.zeros(b)]
    return layers


def _logits(layers: Layers, z: np.ndarray) -> np.ndarray:
    h = z
    for k in range(0, len(layers) - 2, 2):
        h = np.maximum(h @ layers[k] + layers[k + 1], 0.0)
    return (h @ layers[-2] + layers[-1]).ravel()


def _train(
    layers: Layers,
    z: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch: int,
    pos_weight: float,
    last_only: bool,
    seed: int,
) -> Layers:
    """Adam on a weighted cross-entropy; with `last_only` only the output layer moves (the frozen-network strategies)."""
    if len(y) == 0 or epochs <= 0:
        return [a.copy() for a in layers]
    import torch  # noqa: PLC0415 - imported here so scoring a loaded detector never needs torch

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        n_layers = len(layers)
        params = [
            torch.tensor(a, dtype=torch.float32, requires_grad=(not last_only or i >= n_layers - 2)) for i, a in enumerate(layers)
        ]
        opt = torch.optim.Adam([p for p in params if p.requires_grad], lr=lr)
        xt = torch.from_numpy(z.astype(np.float32))
        yt = torch.from_numpy(y.astype(np.float32))
        w = torch.tensor(pos_weight, dtype=torch.float32)
        rng = np.random.default_rng(seed)
        n = len(y)
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch):
                idx = torch.from_numpy(order[s : s + batch])
                h = xt[idx]
                for k in range(0, n_layers - 2, 2):
                    h = torch.relu(h @ params[k] + params[k + 1])
                logit = (h @ params[-2] + params[-1]).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt[idx], pos_weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return [p.detach().numpy().astype(np.float64) for p in params]
    finally:
        torch.set_num_threads(prev_threads)


@register("lebichot_cl")
class Detector(BaseDetector):
    """A dense network under one of five update strategies, replayed over a label-delayed stream."""

    name = "lebichot_cl"
    paradigm = "tabular"
    requires = Requirements(features=True, labels=True)
    version = "1"

    def __init__(
        self,
        strategy: str = "frze",
        n_members: int = 10,
        hidden: tuple[int, ...] | list[int] = (64, 32),
        init_days: int = 61,
        gap_days: int = 7,
        window_days: int = 1,
        epochs_init: int = 6,
        epochs_update: int = 5,
        lr_init: float = 2e-3,
        lr_update: float = 1e-3,
        batch_size: int = 512,
        update_batch_size: int = 64,
        pos_weight: float = 20.0,
        seed: int = 0,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy {strategy!r} is not one of {list(STRATEGIES)}")
        if n_members < 1 or window_days < 1 or gap_days < 0 or init_days < 1:
            raise ValueError("n_members, window_days and init_days must be at least 1 and gap_days at least 0")
        self.strategy = strategy
        self.n_members = int(n_members)
        self.hidden = tuple(int(h) for h in hidden)
        self.init_days = int(init_days)
        self.gap_days = int(gap_days)
        self.window_days = int(window_days)
        self.epochs_init = int(epochs_init)
        self.epochs_update = int(epochs_update)
        self.lr_init = float(lr_init)
        self.lr_update = float(lr_update)
        self.batch_size = int(batch_size)
        self.update_batch_size = int(update_batch_size)
        self.pos_weight = float(pos_weight)
        self.seed = int(seed)
        self._columns: list[str] = []
        self._centre = np.zeros(0)
        self._scale = np.ones(0)
        self._members: list[Layers] = []
        self._t0 = 0.0  # seconds: day 0 of the stream
        self._trained_through = -1  # the last stream day whose labels the network has absorbed
        self._steps = 0
        self._buffer: list[tuple[int, np.ndarray, np.ndarray]] = []  # (day, z, y) kept for the retrain strategy only
        self._buffer_layout: list[tuple[int, int]] = []  # (day, rows) of the saved buffer, read back by _load_files

    def get_params(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "n_members": self.n_members,
            "hidden": list(self.hidden),
            "init_days": self.init_days,
            "gap_days": self.gap_days,
            "window_days": self.window_days,
            "epochs_init": self.epochs_init,
            "epochs_update": self.epochs_update,
            "lr_init": self.lr_init,
            "lr_update": self.lr_update,
            "batch_size": self.batch_size,
            "update_batch_size": self.update_batch_size,
            "pos_weight": self.pos_weight,
            "seed": self.seed,
        }

    # -- preprocessing ------------------------------------------------------------------------------------------------
    @property
    def _n_members_eff(self) -> int:
        return self.n_members if self.strategy == "frze" else 1

    @staticmethod
    def _signed_log(a: np.ndarray) -> np.ndarray:
        return np.sign(a) * np.log1p(np.abs(a))

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        return self._signed_log(X.reindex(columns=self._columns).to_numpy(dtype="float64", na_value=np.nan))

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        raw = self._matrix(X)
        z = (np.where(np.isnan(raw), self._centre, raw) - self._centre) / self._scale
        return np.clip(z, -8.0, 8.0)

    def _fit_scaler(self, X: pd.DataFrame, rows: np.ndarray) -> None:
        self._columns = [str(c) for c in X.columns]
        raw = self._signed_log(X.to_numpy(dtype="float64", na_value=np.nan)[rows])
        centre = np.array([np.nanmedian(raw[:, j]) if np.isfinite(raw[:, j]).any() else 0.0 for j in range(raw.shape[1])])
        filled = np.where(np.isnan(raw), centre, raw)
        sd = filled.std(axis=0)
        self._centre = centre
        self._scale = np.where(sd > 0, sd, 1.0)

    # -- the strategies -----------------------------------------------------------------------------------------------
    def _train_init(self, z: np.ndarray, y: np.ndarray) -> None:
        sizes = [z.shape[1], *self.hidden, 1]
        self._members = []
        for m in range(self._n_members_eff):
            layers = _init_member(np.random.default_rng(self.seed + 1000 * m), sizes)
            self._members.append(
                _train(
                    layers, z, y, epochs=self.epochs_init, lr=self.lr_init, batch=self.batch_size,
                    pos_weight=self.pos_weight, last_only=False, seed=self.seed + 1000 * m + 1,
                )
            )  # fmt: skip

    def step(self, X: pd.DataFrame, y: np.ndarray, *, day: int | None = None) -> BaseDetector:
        """Absorb one labelled window with the chosen strategy. `day` is its stream day (the last one of the window)."""
        return self._step_zy(self._z(X), np.asarray(y, dtype="float64"), day)

    def _step_zy(self, z: np.ndarray, yy: np.ndarray, day: int | None) -> BaseDetector:
        if not self._members:
            raise RuntimeError("fit the detector before updating it")
        self._steps += 1
        if self.strategy == "retrain":
            if day is not None:
                self._buffer.append((day, z, yy))
                keep = day - self.init_days
                self._buffer = [b for b in self._buffer if b[0] > keep]
            zs = np.vstack([b[1] for b in self._buffer]) if self._buffer else z
            ys = np.concatenate([b[2] for b in self._buffer]) if self._buffer else yy
            self._train_init(zs, ys)
        elif self.strategy in ("finetune", "frz", "frze"):
            last_only = self.strategy != "finetune"
            self._members = [
                _train(
                    layers, z, yy, epochs=self.epochs_update, lr=self.lr_update, batch=self.update_batch_size,
                    pos_weight=self.pos_weight, last_only=last_only, seed=self.seed + 7919 * self._steps + 1000 * m,
                )
                for m, layers in enumerate(self._members)
            ]  # fmt: skip
        if day is not None:
            self._trained_through = max(self._trained_through, day)
        return self

    # -- BaseDetector -------------------------------------------------------------------------------------------------
    def fit(self, train: TrainView) -> BaseDetector:
        if train.X is None:
            raise ValueError("this detector needs the point-in-time features")
        t = _seconds(train.events["event_time"])
        self._t0 = float(np.floor(t.min() / _DAY) * _DAY)
        day = np.floor((t - self._t0) / _DAY).astype("int64")
        n_days = int(day.max()) + 1
        init = max(1, min(self.init_days, int(0.6 * n_days)))  # a short window falls back to 60 percent of its days
        y = np.asarray(train.labels, dtype="float64")
        self._fit_scaler(train.X, np.flatnonzero(day < init))
        z = self._z(train.X)
        self._steps = 0
        self._buffer = []
        in_init = day < init
        self._train_init(z[in_init], y[in_init])
        if self.strategy == "retrain":
            for d in range(max(0, init - self.init_days), init):
                m = day == d
                self._buffer.append((d, z[m], y[m]))
        self._trained_through = init - 1
        if self.strategy != "batch":
            first = init + self.gap_days
            for t_day in range(first, n_days + 1, self.window_days):  # day t_day may use labels through t_day - gap_days
                hi = t_day - self.gap_days
                lo = max(init, hi - self.window_days + 1)
                rows = (day >= lo) & (day <= hi)
                if rows.any():
                    self._step_zy(z[rows], y[rows], hi)
        return self

    def update(self, new: TrainView) -> BaseDetector:
        """Absorb new labelled windows: one `step` per `window_days` of the stream, oldest first. The labels in `new` are taken as
        arrived (apply the label delay before calling, as `drift.py` does)."""
        if new.X is None:
            raise ValueError("this detector needs the point-in-time features")
        if not self._members:
            return self.fit(new)
        day = np.floor((_seconds(new.events["event_time"]) - self._t0) / _DAY).astype("int64")
        y = np.asarray(new.labels, dtype="float64")
        for start in range(int(day.min()), int(day.max()) + 1, self.window_days):
            rows = (day >= start) & (day < start + self.window_days)
            if rows.any():
                self.step(new.X.loc[rows], y[rows], day=int(day[rows].max()))
        return self

    def snapshot(self) -> list[Layers]:
        """A deep copy of the network weights, for the plasticity and stability matrix."""
        return copy.deepcopy(self._members)

    def score_with(self, members: list[Layers], X: pd.DataFrame) -> np.ndarray:
        """Score `X` with a snapshot instead of the current weights."""
        return self._score_z(members, self._z(X))

    @staticmethod
    def _score_z(members: list[Layers], z: np.ndarray) -> np.ndarray:
        total = np.zeros(len(z))
        for layers in members:
            total += expit(_logits(layers, z))
        return total / len(members)

    def score(self, batch: ScoreView) -> np.ndarray:
        if batch.X is None:
            raise ValueError("this detector needs the point-in-time features")
        if not self._members:
            raise RuntimeError("fit or load the detector before scoring")
        return self._score_z(self._members, self._z(batch.X))

    # -- persistence: float64 weights in an .npz, the rest in detector.json -----------------------------------------------
    def _get_state(self) -> dict[str, Any]:
        return {
            "columns": self._columns,
            "t0": self._t0,
            "trained_through": self._trained_through,
            "steps": self._steps,
            "buffer": [[int(d), int(len(y))] for d, _, y in self._buffer],
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state["columns"])
        self._t0 = float(state["t0"])
        self._trained_through = int(state["trained_through"])
        self._steps = int(state["steps"])
        self._buffer_layout = [(int(d), int(n)) for d, n in state.get("buffer", [])]

    def _save_files(self, directory: Path) -> None:
        arrays: dict[str, np.ndarray] = {"centre": self._centre, "scale": self._scale}
        for m, layers in enumerate(self._members):
            for k, a in enumerate(layers):
                arrays[f"m{m}_l{k}"] = a
        if self._buffer:  # the retrain strategy trains on these days again at every update
            arrays["buffer_z"] = np.vstack([b[1] for b in self._buffer])
            arrays["buffer_y"] = np.concatenate([b[2] for b in self._buffer])
        np.savez(directory / _WEIGHTS, **arrays)  # type: ignore[arg-type]

    def _load_files(self, directory: Path) -> None:
        with np.load(directory / _WEIGHTS) as z:
            self._centre = z["centre"]
            self._scale = z["scale"]
            members: list[Layers] = []
            m = 0
            while f"m{m}_l0" in z.files:
                members.append([z[f"m{m}_l{k}"] for k in range(2 * (len(self.hidden) + 1))])
                m += 1
            self._buffer = []
            if self._buffer_layout:
                bz, by = z["buffer_z"], z["buffer_y"]
                start = 0
                for d, n in self._buffer_layout:
                    self._buffer.append((d, bz[start : start + n], by[start : start + n]))
                    start += n
        self._members = members
