"""Fraud-team metrics: what an analyst queue actually experiences.

All metrics take an alert *budget* (fraction of events the team can review). The top
``ceil(budget * n)`` events by score become alerts; everything is measured on those.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _check(y, score, budget):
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


def alert_mask(score, budget: float = 0.01) -> np.ndarray:
    """Boolean mask of the top ``ceil(budget*n)`` scores. Ties break by row order (stable)."""
    score = np.asarray(score, dtype="float64")
    k = max(1, math.ceil(budget * score.size))
    order = np.argsort(-score, kind="stable")[:k]
    mask = np.zeros(score.size, dtype=bool)
    mask[order] = True
    return mask


def recall_at_budget(y, score, budget: float = 0.01) -> float:
    """Share of fraud events that land in the alert queue. NaN when there is no fraud."""
    y, score = _check(y, score, budget)
    return float(alert_mask(score, budget)[y].mean()) if y.any() else float("nan")


def dollar_recall(y, score, amount, budget: float = 0.01) -> float:
    """Share of fraud *dollars* caught in the alert queue."""
    y, score = _check(y, score, budget)
    amount = np.asarray(amount, dtype="float64")
    total = amount[y].sum()
    if not y.any() or total <= 0:
        return float("nan")
    return float(amount[alert_mask(score, budget) & y].sum() / total)


def fp_per_tp(y, score, budget: float = 0.01) -> float:
    """False alerts per caught fraud (the analyst's cost of one catch). inf if nothing is caught."""
    y, score = _check(y, score, budget)
    m = alert_mask(score, budget)
    tp = int((m & y).sum())
    fp = int(m.sum()) - tp
    return float("inf") if tp == 0 else fp / tp


def recall_by_typology(y, score, typology, budget: float = 0.01) -> dict[str, float]:
    """Recall at the global alert budget, split by fraud typology (fraud events only)."""
    y, score = _check(y, score, budget)
    typ = pd.Series(np.asarray(typology, dtype=object))
    m = alert_mask(score, budget)
    out: dict[str, float] = {}
    for name in sorted(typ[y].dropna().unique()):
        sel = y & (typ == name).to_numpy()
        out[str(name)] = float(m[sel].mean())
    return out


def auc(y, score) -> float:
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
    return {"median_us": float(np.median(us)), "p95_us": float(np.percentile(us, 95)), "n": float(us.size)}
