"""dbdt: Deep Boosting Decision Trees (Xu, Wang, Liao and Wang, Decision Support Systems 2023), written from the paper notes.

Many soft decision trees whose inner nodes are tiny neural networks are trained jointly as a boosted ensemble: tree t is fitted to
the exponential-loss residual left by trees 1 to t-1, and the ensemble score is the sum of the tree outputs. Two training modes:
"sgd" minimises the average exponential loss with Adam (the paper's DBDT-SGD); "com" is the paper's compositional AUC training
(DBDT-Com): a squared-AUC min-max objective evaluated after one gradient step on the exponential loss, solved with a
moving-average, momentum and adaptive-step primal-dual loop. The defaults are small so the contract check runs in seconds.
Deviations from the paper are listed in paper.yaml and README.md. Weights are saved as .npz (no pickle).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.schema import Requirements

_PARAM_NAMES = ("W1", "b1", "W2", "b2", "leaf")
_WEIGHTS_FILE = "weights.npz"
_LOG_THRESHOLD = 100.0  # columns whose largest absolute value exceeds this get a signed log1p before standard scaling
_Z_CLIP = 10.0


def init_params(n_features: int, n_trees: int, depth: int, hidden: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """Xavier-uniform node weights and small random leaf values. Inner nodes are heap-ordered: node i has children 2i+1, 2i+2."""
    n_nodes = 2**depth - 1
    n_leaves = 2**depth

    def xavier(shape: tuple[int, ...], fan_in: int, fan_out: int) -> torch.Tensor:
        bound = math.sqrt(6.0 / (fan_in + fan_out))
        return (torch.rand(shape, generator=gen) * 2.0 - 1.0) * bound

    return {
        "W1": xavier((n_trees, n_nodes, n_features, hidden), n_features, hidden),
        "b1": torch.zeros(n_trees, n_nodes, hidden),
        "W2": xavier((n_trees, n_nodes, hidden), hidden, 1),
        "b2": torch.zeros(n_trees, n_nodes),
        "leaf": torch.randn(n_trees, n_leaves, generator=gen) * 0.1,
    }


def tree_forward(P: dict[str, torch.Tensor], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft routing of every row through every tree.

    Returns h (rows, trees): each tree's output, the leaf values weighted by the path probabilities; d (rows, trees, nodes):
    each node's probability of going right; pi (rows, trees, nodes): the probability of reaching each inner node.
    """
    hid = torch.relu(torch.einsum("bp,tnph->btnh", x, P["W1"]) + P["b1"])
    d = torch.sigmoid((hid * P["W2"]).sum(-1) + P["b2"])
    depth = int(round(math.log2(P["leaf"].shape[1])))
    pi = torch.ones(x.shape[0], d.shape[1], 1, dtype=x.dtype)
    levels = []
    for lvl in range(depth):
        lo = 2**lvl - 1
        dl = d[:, :, lo : lo + 2**lvl]
        levels.append(pi)
        pi = torch.stack([pi * (1.0 - dl), pi * dl], dim=-1).reshape(x.shape[0], d.shape[1], -1)  # left child, right child
    h = (pi * P["leaf"]).sum(-1)
    return h, d, torch.cat(levels, dim=-1)


def balance_penalty(d: torch.Tensor, pi: torch.Tensor, depth: int, lam1: float) -> torch.Tensor:
    """Regulariser 1 (Eqs. 4 and 5): keep each node from sending every row the same way."""
    alpha = ((pi * d).sum(0) / (pi.sum(0) + 1e-8)).clamp(1e-6, 1.0 - 1e-6)
    return -lam1 * 2.0 ** (-depth) * (0.5 * alpha.log() + 0.5 * (1.0 - alpha).log()).sum()


def weight_penalty(P: dict[str, torch.Tensor], lam2: float) -> torch.Tensor:
    """Regulariser 2 (Eq. 6): squared norm of the node-network weights."""
    return lam2 * sum((P[k] ** 2).sum() for k in ("W1", "b1", "W2", "b2"))


def exp_residual(h: torch.Tensor, y: torch.Tensor, clip: float) -> torch.Tensor:
    """Negative gradient of the exponential loss at the running score of the trees before each tree (a constant, no gradient)."""
    h_prev = (torch.cumsum(h, dim=1) - h).detach()
    yy = y[:, None]
    return yy * torch.exp((-yy * h_prev).clamp(max=clip))


def average_loss(P: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor, cfg: dict[str, float]) -> torch.Tensor:
    """The average exponential-loss objective (Eq. 3): per-tree squared error to the residual plus both regularisers."""
    h, d, pi = tree_forward(P, x)
    r = exp_residual(h, y, cfg["exp_clip"])
    fit = ((h - r) ** 2).mean(0).sum()
    depth = int(round(math.log2(P["leaf"].shape[1])))
    return fit + balance_penalty(d, pi, depth, cfg["lam1"]) + weight_penalty(P, cfg["lam2"])


def auc_psi(s: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, p: float) -> torch.Tensor:
    """Squared-AUC min-max objective (Eq. 10) averaged over a batch; s in [0, 1], y in {-1, +1}, p the positive rate."""
    pos = (y > 0).to(s.dtype)
    neg = 1.0 - pos
    psi = (
        (1.0 - p) * (s - a) ** 2 * pos
        + p * (s - b) ** 2 * neg
        + 2.0 * (1.0 + alpha) * (p * s * neg - (1.0 - p) * s * pos)
        - p * (1.0 - p) * alpha**2
    )
    return psi.mean()


@register("dbdt")
class Detector(BaseDetector):
    """Deep boosting decision trees on the point-in-time features: soft trees with small network splits, boosted jointly."""

    name = "dbdt"
    paradigm = "tabular"
    requires = Requirements(features=True, labels=True)
    version = "1"

    def __init__(
        self,
        n_trees: int = 8,
        depth: int = 3,
        hidden: int = 8,
        epochs: int = 8,
        batch_size: int = 1024,
        mode: str = "com",
        lr: float = 0.01,
        lam1: float = 0.1,
        lam2: float = 0.005,
        inner_step: float = 0.05,
        beta0: float = 0.5,
        beta1: float = 0.9,
        beta2: float = 0.999,
        dual_step: float = 0.1,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 0,
        exp_clip: float = 10.0,
        seed: int = 0,
    ) -> None:
        if mode not in ("com", "sgd"):
            raise ValueError("mode is 'com' (compositional AUC training) or 'sgd' (average exponential loss)")
        if depth < 1 or n_trees < 1 or hidden < 1 or epochs < 0 or batch_size < 2:
            raise ValueError("n_trees, depth and hidden are at least 1, epochs at least 0, batch_size at least 2")
        self.n_trees, self.depth, self.hidden, self.epochs, self.batch_size = n_trees, depth, hidden, epochs, batch_size
        self.mode, self.lr, self.lam1, self.lam2, self.inner_step = mode, lr, lam1, lam2, inner_step
        self.beta0, self.beta1, self.beta2, self.dual_step, self.weight_decay = beta0, beta1, beta2, dual_step, weight_decay
        self.warmup_epochs, self.exp_clip, self.seed = warmup_epochs, exp_clip, seed
        self._columns: list[str] = []
        self._centre = np.zeros(0)
        self._scale = np.ones(0)
        self._logcols = np.zeros(0, dtype=bool)
        self._params: dict[str, torch.Tensor] = {}

    def get_params(self) -> dict[str, Any]:
        keys = (
            "n_trees depth hidden epochs batch_size mode lr lam1 lam2 inner_step beta0 beta1 beta2 dual_step "
            "weight_decay warmup_epochs exp_clip seed"
        ).split()
        return {k: getattr(self, k) for k in keys}

    # -- inputs ----------------------------------------------------------------------------------------------------------

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        raw = X.reindex(columns=self._columns).to_numpy(dtype="float64", na_value=np.nan)
        return np.where(np.isfinite(raw), raw, np.nan)

    def _transform(self, raw: np.ndarray) -> np.ndarray:
        t = np.where(self._logcols, np.sign(raw) * np.log1p(np.abs(raw)), raw)
        t = np.where(np.isnan(t), self._centre, t)
        return np.clip((t - self._centre) / self._scale, -_Z_CLIP, _Z_CLIP).astype("float32")

    # -- training --------------------------------------------------------------------------------------------------------

    def fit(self, train: TrainView) -> BaseDetector:
        if train.X is None:
            raise ValueError("this detector needs the point-in-time features")
        self._columns = [str(c) for c in train.X.columns]
        raw = train.X.to_numpy(dtype="float64", na_value=np.nan)
        raw = np.where(np.isfinite(raw), raw, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-missing column has no maximum or median: handled below
            absmax = np.nan_to_num(np.nanmax(np.abs(raw), axis=0), nan=0.0)
        self._logcols = absmax > _LOG_THRESHOLD
        t = np.where(self._logcols, np.sign(raw) * np.log1p(np.abs(raw)), raw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            centre = np.nanmedian(t, axis=0)
        self._centre = np.where(np.isfinite(centre), centre, 0.0)
        filled = np.where(np.isnan(t), self._centre, t)
        sd = filled.std(axis=0)
        self._scale = np.where(sd > 0, sd, 1.0)
        x = torch.from_numpy(self._transform(raw))
        lab = np.asarray(train.labels).astype(bool)
        y = torch.from_numpy(np.where(lab, 1.0, -1.0).astype("float32"))
        gen = torch.Generator().manual_seed(int(self.seed))
        params = init_params(x.shape[1], self.n_trees, self.depth, self.hidden, gen)
        if lab.any() and (~lab).any() and self.epochs > 0:
            params = self._train(params, x, y, gen)
        elif not (lab.any() and (~lab).any()):
            params["leaf"] = torch.zeros_like(params["leaf"])  # one class only: nothing to separate, a constant score
        self._params = {k: v.detach().clone() for k, v in params.items()}
        return self

    def _cfg(self) -> dict[str, float]:
        return {"lam1": self.lam1, "lam2": self.lam2, "exp_clip": self.exp_clip}

    def _train(
        self, params: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor, gen: torch.Generator
    ) -> dict[str, torch.Tensor]:
        n = x.shape[0]
        steps = max(1, math.ceil(n / self.batch_size))
        cfg = self._cfg()
        for v in params.values():
            v.requires_grad_(True)
        sgd_epochs = self.epochs if self.mode == "sgd" else min(self.warmup_epochs, self.epochs)
        if sgd_epochs:
            opt = torch.optim.Adam(list(params.values()), lr=self.lr, betas=(self.beta1, self.beta2))
            for _ in range(sgd_epochs):
                perm = torch.randperm(n, generator=gen)
                for k in range(steps):
                    idx = perm[k * self.batch_size : (k + 1) * self.batch_size]
                    opt.zero_grad()
                    average_loss(params, x[idx], y[idx], cfg).backward()
                    opt.step()
        if self.mode == "com" and self.epochs > sgd_epochs:
            self._train_compositional(params, x, y, gen, self.epochs - sgd_epochs, steps)
        return params

    def _train_compositional(
        self, params: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor, gen: torch.Generator, epochs: int, steps: int
    ) -> None:
        """Compositional AUC training (Algorithm 2): outer squared-AUC min-max at the point one exponential-loss step away."""
        n = x.shape[0]
        cfg = self._cfg()
        p = float((y > 0).float().mean())
        names = list(_PARAM_NAMES)
        theta = [params[k] for k in names]
        a = torch.tensor(0.5, requires_grad=True)
        b = torch.tensor(0.5, requires_grad=True)
        ab = [a, b]
        alpha = torch.tensor(0.0)
        u: list[torch.Tensor] | None = None
        z = [torch.zeros_like(t) for t in theta + ab]
        z2 = [torch.zeros_like(t) for t in theta + ab]
        step_no = 0
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for k in range(steps):
                i1 = perm[k * self.batch_size : (k + 1) * self.batch_size]
                i2 = torch.randint(0, n, (self.batch_size,), generator=gen)
                # inner map q(theta) = theta - beta * grad of the exponential loss on batch S1 (graph kept for the 2nd order term)
                loss1 = average_loss(params, x[i1], y[i1], cfg)
                g = torch.autograd.grad(loss1, theta, create_graph=True)
                with torch.no_grad():
                    q = [t - self.inner_step * gi for t, gi in zip(theta, g, strict=False)] + [a.detach(), b.detach()]
                    u = q if u is None else [(1.0 - self.beta0) * ui + self.beta0 * qi for ui, qi in zip(u, q, strict=False)]
                # outer gradient at the moving average u on batch S2
                uu = [ui.clone().requires_grad_(True) for ui in u]
                al = alpha.clone().requires_grad_(True)
                h2 = tree_forward(dict(zip(names, uu[:5], strict=False)), x[i2])[0].sum(1)
                f = auc_psi(torch.sigmoid(h2), y[i2], uu[5], uu[6], al, p)
                grads = torch.autograd.grad(f, uu + [al])
                v = list(grads[:5])
                # chain through q: (I - beta * Hessian) v, the Hessian-vector product by double backward
                hv = torch.autograd.grad(g, theta, grad_outputs=v, allow_unused=True)
                outer = [
                    vi - self.inner_step * (hi if hi is not None else torch.zeros_like(vi)) for vi, hi in zip(v, hv, strict=False)
                ]
                outer += [grads[5], grads[6]]
                step_no += 1
                with torch.no_grad():
                    for j, (t, o) in enumerate(zip(theta + ab, outer, strict=False)):
                        o = o + self.weight_decay * t
                        z[j] = self.beta1 * z[j] + (1.0 - self.beta1) * o
                        z2[j] = self.beta2 * z2[j] + (1.0 - self.beta2) * o * o
                        zh = z[j] / (1.0 - self.beta1**step_no)
                        z2h = z2[j] / (1.0 - self.beta2**step_no)
                        t -= self.lr * zh / (z2h.sqrt() + 1e-8)
                    alpha = (alpha + self.dual_step * grads[-1]).clamp(-1.0, 1.0)

    # -- scoring ---------------------------------------------------------------------------------------------------------

    def score(self, batch: ScoreView) -> np.ndarray:
        if batch.X is None:
            raise ValueError("this detector needs the point-in-time features")
        x = torch.from_numpy(self._transform(self._raw(batch.X)))
        out = np.zeros(x.shape[0], dtype="float64")
        with torch.no_grad():
            for lo in range(0, x.shape[0], 16384):
                out[lo : lo + 16384] = tree_forward(self._params, x[lo : lo + 16384])[0].sum(1).double().numpy()
        return out

    # -- persistence -----------------------------------------------------------------------------------------------------

    def _get_state(self) -> dict[str, Any]:
        return {
            "columns": self._columns,
            "centre": self._centre.tolist(),
            "scale": self._scale.tolist(),
            "logcols": self._logcols.tolist(),
        }

    def _set_state(self, state: dict[str, Any]) -> None:
        self._columns = list(state["columns"])
        self._centre = np.asarray(state["centre"], dtype="float64")
        self._scale = np.asarray(state["scale"], dtype="float64")
        self._logcols = np.asarray(state["logcols"], dtype=bool)

    def _save_files(self, directory: Path) -> None:
        np.savez(directory / _WEIGHTS_FILE, **{k: v.numpy() for k, v in self._params.items()})

    def _load_files(self, directory: Path) -> None:
        with np.load(directory / _WEIGHTS_FILE, allow_pickle=False) as z:
            self._params = {k: torch.from_numpy(np.array(z[k])) for k in _PARAM_NAMES}
