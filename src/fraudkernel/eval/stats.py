"""Bootstrap confidence intervals for fraud-team metrics."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def bootstrap_ci(
    metric: Callable[..., float],
    *arrays: ArrayLike,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    cluster: ArrayLike | None = None,
) -> dict[str, float]:
    """Percentile bootstrap of ``metric(*arrays)`` over events (resampled with replacement).

    ``arrays`` must share their first axis. Resamples where the metric is NaN (for example
    no fraud drawn) are dropped and counted in ``n_valid``. Returns ``estimate`` (on the
    full data), ``lo``, ``hi`` and ``n_valid``. Seeded, so the same call gives the same interval.

    ``cluster`` (one label per row, for example ``case_id`` with legit rows labelled by account, or the day) makes
    the bootstrap resample whole clusters instead of single events. Fraud arrives in bursts, so an event-level
    interval overstates the effective sample size; use ``cluster`` whenever events share a case or a day.
    """
    if not arrays:
        raise ValueError("need at least one array")
    arrs = [np.asarray(a) for a in arrays]
    n = arrs[0].shape[0]
    if n == 0 or any(a.shape[0] != n for a in arrs):
        raise ValueError("arrays must be non-empty and the same length")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    est = float(metric(*arrs))
    rng = np.random.default_rng(seed)
    vals = []
    groups = None
    if cluster is not None and n_boot > 0:
        cl = np.asarray(cluster)
        if cl.shape[0] != n:
            raise ValueError("cluster must have one label per row")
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
