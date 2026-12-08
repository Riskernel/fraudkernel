"""Fraud-team metrics: what an analyst queue actually experiences.

All metrics take an alert *budget* (fraction of events the team can review). The top
``ceil(budget * n)`` events by score become alerts; everything is measured on those.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, roc_auc_score


def _check(y: ArrayLike, score: ArrayLike, budget):
    y = np.asarray(y)
    score = np.asarray(score, dtype="float64")
    if y.size == 0:
        raise ValueError("empty input")
    if y.shape != score.shape:
        raise ValueError("y and score must have the same length")
    if np.isnan(score).any():
        raise ValueError("score contains NaN")
    if not 0 < budget <= 1:
        raise ValueError("budget must be in (0, 1]")
    return y.astype(bool), score


def alert_mask(score: ArrayLike, budget: float = 0.01) -> np.ndarray:
    """Boolean mask of the top ``ceil(budget*n)`` scores. Ties break by row order (stable)."""
    score = np.asarray(score, dtype="float64")
    k = max(1, math.ceil(budget * score.size))
    order = np.argsort(-score, kind="stable")[:k]
    mask = np.zeros(score.size, dtype=bool)
    mask[order] = True
    return mask


def recall_at_budget(y: ArrayLike, score: ArrayLike, budget: float = 0.01) -> float:
    """Share of fraud events that land in the alert queue. NaN when there is no fraud."""
    y, score = _check(y, score, budget)
    return float(alert_mask(score, budget)[y].mean()) if y.any() else float("nan")


def dollar_recall(y: ArrayLike, score: ArrayLike, amount: ArrayLike, budget: float = 0.01) -> float:
    """Share of fraud *dollars* caught in the alert queue."""
    y, score = _check(y, score, budget)
    amount = np.asarray(amount, dtype="float64")
    total = amount[y].sum()
    if not y.any() or total <= 0:
        return float("nan")
    return float(amount[alert_mask(score, budget) & y].sum() / total)


def fp_per_tp(y: ArrayLike, score: ArrayLike, budget: float = 0.01) -> float:
    """False alerts per caught fraud (the analyst's cost of one catch). inf if nothing is caught."""
    y, score = _check(y, score, budget)
    m = alert_mask(score, budget)
    tp = int((m & y).sum())
    fp = int(m.sum()) - tp
    return float("inf") if tp == 0 else fp / tp


def recall_by_typology(y: ArrayLike, score: ArrayLike, typology: ArrayLike, budget: float = 0.01) -> dict[str, float]:
    """Recall at the global alert budget, split by fraud typology (fraud events only)."""
    y, score = _check(y, score, budget)
    typ = pd.Series(np.asarray(typology, dtype=object))
    m = alert_mask(score, budget)
    out: dict[str, float] = {}
    for name in sorted(typ[y].dropna().unique()):
        sel = y & (typ == name).to_numpy()
        out[str(name)] = float(m[sel].mean())
    return out


def auc(y: ArrayLike, score: ArrayLike) -> float:
    """ROC AUC (the number that looks great on a random split). NaN with one class only."""
    y = np.asarray(y).astype(bool)
    if y.size == 0:
        raise ValueError("empty input")
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, dtype="float64")))


def per_event_scoring_time(
    score_fn: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame, n_events: int = 200
) -> dict[str, float]:
    """Measured single-event scoring latency in microseconds (``time.perf_counter``).

    Scores ``n_events`` rows one at a time, as an online service would. Includes pandas
    overhead of slicing one row, so treat it as an upper bound on model cost. Machine
    dependent: never compare across computers.
    """
    if len(X) == 0:
        raise ValueError("empty input")
    idx = np.linspace(0, len(X) - 1, num=min(n_events, len(X))).astype(int)
    score_fn(X.iloc[idx[:1]])  # warm-up, not timed
    times = []
    for i in idx:
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        score_fn(row)
        times.append(time.perf_counter() - t0)
    us = np.asarray(times) * 1e6
    return {
        "median_us": float(np.median(us)),
        "p95_us": float(np.percentile(us, 95)),
        "p99_us": float(np.percentile(us, 99)),
        "n": float(us.size),
    }


def pr_auc(y: ArrayLike, score: ArrayLike) -> float:
    """Area under the precision-recall curve (average precision). NaN with one class only.

    On rare fraud this is the number to read next to :func:`auc`: a high AUC with a low
    PR-AUC means the queue is full of false alerts. Its no-skill baseline is the fraud rate.
    """
    y = np.asarray(y).astype(bool)
    if y.size == 0:
        raise ValueError("empty input")
    if y.all() or not y.any():
        return float("nan")
    return float(average_precision_score(y, np.asarray(score, dtype="float64")))


def calibration_table(y: ArrayLike, prob: ArrayLike, n_bins: int = 10, *, binning: str = "count") -> pd.DataFrame:
    """Reliability table: bins of a probability score against the observed fraud rate.

    ``binning="count"`` (the default, and what every published number uses) makes equal-count bins: each holds about the
    same number of rows, so on rare fraud the top bin is wide and most bins sit near zero. ``binning="width"`` makes
    equal-width bins on [0, 1] (``[0, 1/n_bins)``, ..., the last one closed at 1); bins that no row falls into are
    left out of the table, so it can have fewer than ``n_bins`` rows. Columns: ``bin`` (the bin's position, from 0),
    ``n``, ``mean_score``, ``fraud_rate``. Raises if ``prob`` is outside [0, 1], because a raw model margin or rule
    points are not probabilities.
    """
    y = np.asarray(y).astype(bool)
    p = np.asarray(prob, dtype="float64")
    if y.size == 0:
        raise ValueError("empty input")
    if y.shape != p.shape:
        raise ValueError("y and prob must have the same length")
    if np.isnan(p).any():
        raise ValueError("prob contains NaN")
    if p.min() < 0 or p.max() > 1:
        raise ValueError("calibration needs probabilities in [0, 1]")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    if binning not in ("count", "width"):
        raise ValueError("binning must be 'count' (equal-count bins) or 'width' (equal-width bins)")
    if binning == "width":
        which = np.minimum((p * n_bins).astype(int), n_bins - 1)
        groups = [(i, np.flatnonzero(which == i)) for i in range(n_bins)]
    else:
        order = np.argsort(p, kind="stable")
        groups = list(enumerate(np.array_split(order, min(n_bins, y.size))))
    rows = []
    for i, idx in groups:
        if idx.size:
            rows.append({"bin": i, "n": int(idx.size), "mean_score": float(p[idx].mean()), "fraud_rate": float(y[idx].mean())})
    return pd.DataFrame(rows)


def brier_score(y: ArrayLike, prob: ArrayLike) -> float:
    """Mean squared error between a probability score and the 0/1 label (lower is better)."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(prob, dtype="float64")
    if y.size == 0:
        raise ValueError("empty input")
    if y.shape != p.shape:
        raise ValueError("y and prob must have the same length")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y: ArrayLike, prob: ArrayLike, n_bins: int = 10, *, binning: str = "count") -> float:
    """Count-weighted gap between mean score and observed fraud rate across the bins of :func:`calibration_table`.

    ``binning`` is passed through: equal-count bins by default, equal-width with ``"width"``.
    """
    t = calibration_table(y, prob, n_bins, binning=binning)
    return float((t["n"] * (t["mean_score"] - t["fraud_rate"]).abs()).sum() / t["n"].sum())


def recall_at_fpr(y: ArrayLike, score: ArrayLike, fpr: float = 0.01) -> float:
    """Share of fraud caught when at most a fraction ``fpr`` of legitimate events may alert.

    With ``k = floor(fpr * n_neg)``, the threshold is the (k+1)-th largest legitimate score and
    an event alerts only if its score is strictly greater than it. At most ``k`` legitimate
    events can alert, and tied scores never push the false-positive rate above ``fpr``
    (a tie at the threshold means no event with that score alerts, fraud included). When the
    allowance covers every legitimate event, or there are none, every event alerts.
    NaN when there is no fraud.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype="float64")
    if y.size == 0:
        raise ValueError("empty input")
    if y.shape != score.shape:
        raise ValueError("y and score must have the same length")
    if np.isnan(score).any():
        raise ValueError("score contains NaN")
    if not 0 <= fpr <= 1:
        raise ValueError("fpr must be in [0, 1]")
    pos = y.astype(bool)
    if not pos.any():
        return float("nan")
    neg_scores = score[~pos]
    k = math.floor(fpr * neg_scores.size)
    if k >= neg_scores.size:
        return 1.0
    threshold = np.partition(neg_scores, neg_scores.size - 1 - k)[neg_scores.size - 1 - k]
    return float((score[pos] > threshold).mean())


def drift_degradation(values: ArrayLike) -> float:
    """Last value divided by the first, for a metric measured over successive time windows.

    1.0 means no change, below 1.0 means the metric fell. NaN with fewer than two windows or
    when the first value is 0 or NaN.
    """
    v = np.asarray(values, dtype="float64").ravel()
    if v.size < 2 or np.isnan(v[0]) or v[0] == 0:
        return float("nan")
    return float(v[-1] / v[0])


def _code_name(reason: Any) -> str:
    return reason if isinstance(reason, str) else str(reason.code)


def reason_code_coverage(reasons: Sequence[Sequence[object]]) -> float:
    """Share of alerts that carry at least one reason code. NaN for an empty list."""
    if len(reasons) == 0:
        return float("nan")
    return float(np.mean([len(r) >= 1 for r in reasons]))


def reason_code_stability(
    explain_fn: Callable[[pd.DataFrame], Sequence[Sequence[object]]],
    X: pd.DataFrame,
    *,
    noise: float = 0.01,
    seed: int = 0,
    top_k: int = 3,
) -> float:
    """Mean Jaccard similarity of reason-code sets before and after small input noise.

    ``explain_fn(X)`` returns one list of reason codes per row, strongest first; a code is a
    plain string or any object with a ``.code`` attribute. The first ``top_k`` code names of each
    row are compared between ``X`` and a copy whose numeric columns are multiplied by
    ``1 + noise * N(0, 1)`` (seeded with ``numpy.random.default_rng(seed)``). Two empty sets count
    as identical (1.0). NaN for empty ``X``.
    """
    if len(X) == 0:
        return float("nan")
    num_cols = list(X.select_dtypes(include="number").columns)
    X2 = X.copy()
    rng = np.random.default_rng(seed)
    if num_cols:
        eps = rng.standard_normal((len(X), len(num_cols)))
        X2[num_cols] = X[num_cols].to_numpy(dtype="float64") * (1.0 + noise * eps)
    base, pert = explain_fn(X), explain_fn(X2)
    if len(base) != len(X) or len(pert) != len(X):
        raise ValueError("explain_fn must return one list of reasons per row")
    sims = []
    for a, b in zip(base, pert, strict=True):
        sa = {_code_name(r) for r in list(a)[:top_k]}
        sb = {_code_name(r) for r in list(b)[:top_k]}
        union = sa | sb
        sims.append(len(sa & sb) / len(union) if union else 1.0)
    return float(np.mean(sims))
