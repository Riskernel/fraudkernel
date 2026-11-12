"""The vectorised cluster bootstrap gives the same resamples, row for row, as the Python loop it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from fraudkernel.eval.stats import bootstrap_ci


def _old_cluster_index_stream(cl, n_boot, seed):
    """Reference: the pre-vectorisation implementation, kept verbatim (np.split plus a concatenate loop)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(cl, kind="stable")
    _, starts = np.unique(cl[order], return_index=True)
    groups = np.split(order, starts[1:])
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]


def _old_bootstrap_ci(metric, *arrays, n_boot=200, alpha=0.05, seed=0, cluster=None):
    arrs = [np.asarray(a) for a in arrays]
    n = arrs[0].shape[0]
    est = float(metric(*arrs))
    rng = np.random.default_rng(seed)
    vals = []
    groups = None
    if cluster is not None and n_boot > 0:
        cl = np.asarray(cluster)
        order = np.argsort(cl, kind="stable")
        _, starts = np.unique(cl[order], return_index=True)
        groups = np.split(order, starts[1:])
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        v = metric(*[a[idx] for a in arrs])
        if np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return {"estimate": est, "lo": float("nan"), "hi": float("nan"), "n_valid": 0}
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "n_valid": len(vals)}


def _layouts():
    rng = np.random.default_rng(7)
    n = 3000
    yield "sorted_blocks", np.repeat(np.arange(60), 50)
    yield "all_size_one", np.arange(n)
    yield "one_cluster", np.zeros(n, dtype=int)
    yield "unsorted_ints", rng.integers(0, 90, n)
    yield "string_labels", rng.choice(np.array(["mon", "tue", "wed", "thu", "fri", "sat", "sun", "case_17", "acct_9"]), n)
    yield "skewed_sizes", np.concatenate([np.zeros(2000, dtype=int), rng.integers(1, 400, 1000)])
    yield "two_clusters", rng.integers(0, 2, n)
    yield "single_row", np.array([3])
    yield "negative_and_float_labels", rng.choice([-2.5, -1.0, 0.0, 3.5, 11.0], n)


@pytest.mark.parametrize("name,cl", list(_layouts()), ids=[x[0] for x in _layouts()])
@pytest.mark.parametrize("seed", [0, 1, 5, 123])
def test_cluster_resamples_are_bitwise_identical_to_the_loop(name, cl, seed):
    n = len(cl)
    seen: list[np.ndarray] = []

    def record(rows):
        seen.append(np.array(rows))
        return float(len(rows))

    bootstrap_ci(record, np.arange(n), n_boot=25, seed=seed, cluster=cl)
    got = seen[1:]  # the first call is the point estimate on the full data
    want = _old_cluster_index_stream(cl, 25, seed)
    assert len(got) == len(want) == 25
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype
        assert np.array_equal(a, b)


@pytest.mark.parametrize("name,cl", list(_layouts()), ids=[x[0] for x in _layouts()])
def test_cluster_bootstrap_outputs_match_the_old_implementation(name, cl):
    rng = np.random.default_rng(3)
    n = len(cl)
    y = (rng.random(n) < 0.2).astype(int)
    s = y + rng.normal(0, 0.8, n)

    def metric(yy, ss):
        # order-sensitive on purpose: a different row order would change it
        return float(np.mean(ss[yy == 1]) - np.mean(ss[yy == 0]) + 1e-3 * ss[0]) if 0 < yy.sum() < len(yy) else float("nan")

    for seed in (0, 2, 9):
        new = bootstrap_ci(metric, y, s, n_boot=60, seed=seed, cluster=cl)
        old = _old_bootstrap_ci(metric, y, s, n_boot=60, seed=seed, cluster=cl)
        assert repr(new) == repr(old)  # repr so that NaN equals NaN and floats must match to the last digit


def test_event_level_bootstrap_is_unchanged():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.3).astype(int)
    s = rng.random(500) + y
    new = bootstrap_ci(lambda a, b: float(b[a == 1].mean()), y, s, n_boot=80, seed=4)
    old = _old_bootstrap_ci(lambda a, b: float(b[a == 1].mean()), y, s, n_boot=80, seed=4)
    assert repr(new) == repr(old)
