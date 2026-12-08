"""DeepWalk in numpy: uniform random walks over a graph, then skip-gram with negative sampling on the walks.

DeepWalk reads random walks as sentences and node ids as words, then learns one vector per node so that nodes that appear
near each other on walks get nearby vectors. The paper's settings (10 walks per node, length 80, dimension 128, window 5)
are the defaults of :func:`deepwalk`.

The paper does not say which skip-gram flavour it used, so this is the standard one: skip-gram with negative sampling, noise
drawn from degree to the power 0.75, a fixed window, one pass over the walks, a learning rate that decays linearly. It trains in
mini-batches; a node that appears many times in one batch (a hub) has its summed gradient divided by the square root of its
count, which keeps the step bounded. Everything is a pure function of the arguments and the seed.
"""

from __future__ import annotations

import numpy as np

__all__ = ["PAPER_SETTINGS", "build_csr", "deepwalk", "random_walks"]

PAPER_SETTINGS: dict[str, int] = {"walks_per_node": 10, "walk_length": 80, "dim": 128, "window": 5}


def build_csr(n_nodes: int, src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undirected CSR adjacency (``indptr``, ``indices``) from edge lists; each edge is stored in both directions."""
    a = np.concatenate([src, dst]).astype("int64")
    b = np.concatenate([dst, src]).astype("int64")
    order = np.argsort(a, kind="stable")
    indices = b[order].astype("int32")
    indptr = np.zeros(n_nodes + 1, dtype="int64")
    np.cumsum(np.bincount(a, minlength=n_nodes), out=indptr[1:])
    return indptr, indices


def random_walks(
    indptr: np.ndarray, indices: np.ndarray, starts: np.ndarray, length: int, rng: np.random.Generator
) -> np.ndarray:
    """One uniform random walk of ``length`` nodes from each start node. Every start node must have at least one neighbour."""
    walks = np.empty((len(starts), length), dtype="int32")
    cur = starts.astype("int64")
    walks[:, 0] = cur
    for step in range(1, length):
        lo = indptr[cur]
        deg = indptr[cur + 1] - lo
        pick = (rng.random(len(cur)) * deg).astype("int64")
        cur = indices[lo + np.minimum(pick, deg - 1)].astype("int64")
        walks[:, step] = cur
    return walks


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _scatter(weights: np.ndarray, ids: np.ndarray, grads: np.ndarray, lr: float) -> None:
    """``weights[id] -= lr * (sum of that id's grads) / sqrt(count)`` for every distinct id, without a Python loop."""
    order = np.argsort(ids, kind="stable")
    s = ids[order]
    first = np.flatnonzero(np.concatenate([[True], s[1:] != s[:-1]]))
    sums = np.add.reduceat(grads[order], first, axis=0)
    counts = np.diff(np.concatenate([first, [len(s)]]))
    weights[s[first]] -= (lr / np.sqrt(counts)).astype(weights.dtype)[:, None] * sums


def _train_pairs(
    w_in: np.ndarray, w_out: np.ndarray, centres: np.ndarray, contexts: np.ndarray, cdf: np.ndarray, *, negatives: int, lr: float,
    batch: int, rng: np.random.Generator,
) -> None:  # fmt: skip
    n = len(centres)
    perm = rng.permutation(n)
    centres, contexts = centres[perm], contexts[perm]
    neg_all = np.searchsorted(cdf, rng.random(n * negatives)).astype("int64").reshape(n, negatives)
    np.minimum(neg_all, len(cdf) - 1, out=neg_all)
    for lo in range(0, n, batch):
        c = centres[lo : lo + batch].astype("int64")
        o = contexts[lo : lo + batch].astype("int64")
        neg = neg_all[lo : lo + batch]
        vc = w_in[c]
        uo = w_out[o]
        un = w_out[neg]
        gp = _sigmoid((vc * uo).sum(axis=1)) - 1.0
        gn = _sigmoid((un * vc[:, None, :]).sum(axis=2))
        g_in = gp[:, None] * uo + (gn[:, :, None] * un).sum(axis=1)
        g_pos = gp[:, None] * vc
        g_neg = gn[:, :, None] * vc[:, None, :]
        _scatter(w_in, c, g_in, lr)
        _scatter(w_out, np.concatenate([o, neg.ravel()]), np.concatenate([g_pos, g_neg.reshape(-1, vc.shape[1])]), lr)


def deepwalk(
    indptr: np.ndarray,
    indices: np.ndarray,
    *,
    walks_per_node: int = PAPER_SETTINGS["walks_per_node"],
    walk_length: int = PAPER_SETTINGS["walk_length"],
    dim: int = PAPER_SETTINGS["dim"],
    window: int = PAPER_SETTINGS["window"],
    negatives: int = 5,
    lr: float = 0.05,
    min_lr: float = 0.005,
    batch: int = 2048,
    chunk_walks: int = 4000,
    seed: int = 0,
) -> np.ndarray:
    """One ``float32`` vector of ``dim`` numbers per node (isolated nodes keep their random start vector)."""
    n_nodes = len(indptr) - 1
    rng = np.random.default_rng(seed)
    deg = np.diff(indptr)
    w_in = ((rng.random((n_nodes, dim)) - 0.5) / dim).astype("float32")
    w_out = np.zeros((n_nodes, dim), dtype="float32")
    active = np.flatnonzero(deg > 0)
    if len(active) == 0 or walk_length < 2:
        return w_in
    noise = deg.astype("float64") ** 0.75
    cdf = np.cumsum(noise) / noise.sum()
    n_chunks = -(-len(active) // chunk_walks)
    total = walks_per_node * n_chunks
    done = 0
    for _ in range(walks_per_node):
        order = active[rng.permutation(len(active))]
        for k in range(n_chunks):
            walks = random_walks(indptr, indices, order[k * chunk_walks : (k + 1) * chunk_walks], walk_length, rng)
            cs, os_ = [], []
            for d in range(1, min(window, walk_length - 1) + 1):
                cs += [walks[:, :-d].ravel(), walks[:, d:].ravel()]
                os_ += [walks[:, d:].ravel(), walks[:, :-d].ravel()]
            step_lr = lr - (lr - min_lr) * done / max(total - 1, 1)
            _train_pairs(
                w_in, w_out, np.concatenate(cs), np.concatenate(os_), cdf, negatives=negatives, lr=step_lr, batch=batch, rng=rng
            )
            done += 1
    return w_in
