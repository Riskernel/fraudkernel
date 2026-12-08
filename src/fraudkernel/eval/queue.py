"""Analyst-queue views of a score: daily queue recall, label maturity, and the cost-optimal threshold."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraudkernel.features.schema import to_seconds
from fraudkernel.sim.costs import CostModel

from .metrics import alert_mask

SECONDS_PER_DAY = 86_400.0
DEFAULT_GRID_DAYS = (1, 3, 7, 14, 30, 60, 90, 120)


def _days(t: ArrayLike) -> np.ndarray:
    return np.floor(to_seconds(pd.Series(t)) / SECONDS_PER_DAY).astype("int64")


def daily_queue(t: ArrayLike, y: ArrayLike, score: ArrayLike, per_day: int) -> pd.DataFrame:
    """Each day the analysts review the ``per_day`` highest-scoring events of that day.

    Returns one row per day: ``day`` (index from the first day), ``events``, ``fraud``,
    ``alerts``, ``caught``. Days with fewer events than ``per_day`` alert on all of them.
    """
    if per_day < 1:
        raise ValueError("per_day must be at least 1")
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype="float64")
    day = _days(t)
    if not (len(day) == len(y) == len(s)) or len(y) == 0:
        raise ValueError("t, y and score must be non-empty and the same length")
    order = np.lexsort((-s, day))  # by day, then score descending
    d_sorted = day[order]
    starts = np.r_[0, np.flatnonzero(np.diff(d_sorted)) + 1]
    ends = np.r_[starts[1:], len(order)]
    rows = []
    for a, b in zip(starts, ends, strict=True):
        idx = order[a:b]
        top = idx[:per_day]
        rows.append(
            {
                "day": int(d_sorted[a] - day.min()),
                "events": int(idx.size),
                "fraud": int(y[idx].sum()),
                "alerts": int(top.size),
                "caught": int(y[top].sum()),
            }
        )
    return pd.DataFrame(rows)


def daily_queue_recall(t: ArrayLike, y: ArrayLike, score: ArrayLike, per_day: int) -> float:
    """Share of all fraud caught when each day's top ``per_day`` events are reviewed. NaN with no fraud."""
    q = daily_queue(t, y, score, per_day)
    total = int(q["fraud"].sum())
    return float(q["caught"].sum() / total) if total else float("nan")


def _delay_days(t: ArrayLike, label_time: ArrayLike) -> np.ndarray:
    d = (to_seconds(pd.Series(label_time)) - to_seconds(pd.Series(t))) / SECONDS_PER_DAY
    return np.where(np.isfinite(d), np.maximum(d, 0.0), np.inf)  # never-arriving labels are inf


def label_maturity_curve(
    t: ArrayLike, label_time: ArrayLike, y: ArrayLike, grid_days: Sequence[int] = DEFAULT_GRID_DAYS
) -> pd.DataFrame:
    """Share of eventual fraud labels that have arrived ``age_days`` after the event.

    Frauds whose label never arrives stay in the denominator, so the curve may plateau below 1.
    Columns: ``age_days``, ``share_labeled`` (NaN when there is no fraud).
    """
    d = _delay_days(t, label_time)[np.asarray(y).astype(bool)]
    share = [float((d <= g).sum() / d.size) if d.size else float("nan") for g in grid_days]
    return pd.DataFrame({"age_days": list(grid_days), "share_labeled": share})


def recall_with_matured_labels(
    t: ArrayLike,
    label_time: ArrayLike,
    y: ArrayLike,
    score: ArrayLike,
    budget: float,
    grid_days: Sequence[int] = DEFAULT_GRID_DAYS,
) -> pd.DataFrame:
    """Measured recall at the alert budget when only labels that arrived within ``age_days`` count.

    The queue is the same in every row; only the answer key changes. This is the recall you would
    report if you graded the queue ``age_days`` after the events. Columns: ``age_days``, ``recall``, ``fraud_seen``.
    """
    y = np.asarray(y).astype(bool)
    delay = _delay_days(t, label_time)
    mask = alert_mask(score, budget)
    rows = []
    for g in grid_days:
        seen = y & (delay <= g)
        rows.append(
            {"age_days": g, "recall": float(mask[seen].mean()) if seen.any() else float("nan"), "fraud_seen": int(seen.sum())}
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ThresholdChoice:
    """The score cut-off with the best dollar outcome, plus the curve it was read from."""

    threshold: float
    alerts: int
    alert_share: float
    net_benefit: float
    loss_prevented: float
    review_cost: float
    friction_cost: float
    curve: pd.DataFrame  # columns: alerts, threshold, net_benefit; about 200 points, the optimum is one of them
    max_alerts: int | None = None  # analyst capacity the search was limited to (None = unconstrained)
    unconstrained_alerts: int = 0  # the best alert count with no capacity limit
    unconstrained_net_benefit: float = 0.0
    at_capacity: bool = False  # True when the optimum is the capacity limit: benefit was still rising


def cost_optimal_threshold(
    y: ArrayLike,
    score: ArrayLike,
    amount: ArrayLike,
    cost: CostModel | None = None,
    *,
    loss_rate: float = 1.0,
    max_alerts: int | None = None,
) -> ThresholdChoice:
    """Alert on every event with ``score >= threshold`` where net benefit is largest.

    Net benefit = fraud dollars stopped (``amount * loss_rate`` on alerted fraud) minus
    ``cost.review_cost_usd`` per alert minus ``cost.friction_cost_usd`` per false alert. The
    :class:`~fraudkernel.sim.costs.CostModel` defaults are illustrative; pass your own. Alerting on
    nothing is allowed, so a score that costs more than it saves returns ``alerts == 0`` and
    ``threshold == inf``.

    ``max_alerts`` is the analyst capacity: the search is limited to at most that many alerts, and the unconstrained
    optimum is reported next to it (``unconstrained_*``). ``loss_rate=1`` assumes every alerted fraud is stopped before
    the money leaves (pre-authorisation blocking); lower it for post-event review.
    """
    cost = cost or CostModel()
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype="float64")
    amt = np.asarray(amount, dtype="float64")
    if y.size == 0 or not (y.shape == s.shape == amt.shape):
        raise ValueError("y, score and amount must be non-empty and the same length")
    if np.isnan(s).any() or np.isnan(amt).any():
        raise ValueError("score and amount must not contain NaN")
    order = np.argsort(-s, kind="stable")
    so = s[order]
    saved = np.cumsum(np.where(y[order], amt[order] * loss_rate, 0.0))
    k = np.arange(1, y.size + 1)
    fp = k - np.cumsum(y[order])
    net = saved - k * cost.review_cost_usd - fp * cost.friction_cost_usd
    valid = np.r_[so[1:] < so[:-1], True]  # cut only between distinct scores: half a tie is no threshold
    best_free = int(np.argmax(np.where(valid, net, -np.inf)))
    allowed = valid if max_alerts is None else valid & (k <= max_alerts)
    best = int(np.argmax(np.where(allowed, net, -np.inf))) if allowed.any() else best_free
    if net[best] <= 0:
        thr, alerts, nb, sv, rc, fc = math.inf, 0, 0.0, 0.0, 0.0, 0.0
    else:
        alerts = best + 1
        thr, nb, sv = float(so[best]), float(net[best]), float(saved[best])
        rc, fc = alerts * cost.review_cost_usd, float(fp[best]) * cost.friction_cost_usd
    limit = int(min(y.size, max(0.1 * y.size, 3 * (best_free + 1), (max_alerts or 0) * 2)))
    pick = np.unique(np.r_[np.linspace(1, limit, 200).astype(int) - 1, best, best_free])
    curve = pd.DataFrame({"alerts": k[pick], "threshold": so[pick], "net_benefit": net[pick]})
    at_cap = bool(max_alerts is not None and alerts == max_alerts and best != best_free and net[best_free] > net[best])
    return ThresholdChoice(
        thr, alerts, alerts / y.size, nb, sv, rc, fc, curve,
        max_alerts, best_free + 1 if net[best_free] > 0 else 0, float(max(net[best_free], 0.0)), at_cap,
    )  # fmt: skip
