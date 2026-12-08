"""The plasticity and stability matrix and the regret measure of Lebichot et al. (2024), Section 5.

M[i, j] is the accuracy on stream day i of the model that has absorbed the labels up to day j - gap (the model in use on
day j). The diagonal band up to the gap-th diagonal is plasticity: how well a model does on days next to its training
window. Entries more than gap days above the diagonal (the "catastrophic triangle") are stability: how much a day's
accuracy decays after later updates. Entries below the diagonal are never computed (a model older than the day it scores
is not a realistic comparison; the paper ignores that corner too). Regret (Eq. 5):

    R[i, j] = -(M[i, j] - M[i, i + gap]) / M[i, i + gap]    for j > i + gap,

so a positive regret means the later model did worse on day i than the model that had just received day i's labels.
Accuracy is precision among the top `k_alerts` scores of the day ("Pr@k") or the day's average precision ("auprc").
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = ["day_index", "late_label_share", "pr_at_k", "auprc", "plasticity_stability", "regret", "summarise", "run_drift"]
_DAY = 86400.0


def to_seconds(times: pd.Series) -> np.ndarray:
    """Times as float seconds since the epoch, whether the column holds datetimes or numbers (a missing time is NaN)."""
    if pd.api.types.is_datetime64_any_dtype(times):
        return ((pd.to_datetime(times) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype="float64")
    return times.to_numpy(dtype="float64")


def day_index(times: pd.Series, t0: float) -> np.ndarray:
    """Stream day of each event time, counted from `t0` (seconds)."""
    return np.floor((to_seconds(times) - t0) / _DAY).astype("int64")


def late_label_share(
    day: np.ndarray, label_time: np.ndarray, y: np.ndarray, *, gap: int, t0: float, first_day: int, last_day: int
) -> float:
    """Share of the fraud labels that the replay absorbs before they exist in the world.

    The replay absorbs the final label of every event of day u at the start of day u + gap. A fraud label whose `label_time`
    (seconds) is later than that start was not observable then. Counted over events of days first_day - gap .. last_day - gap
    with y > 0; NaN when there are none.
    """
    rows = (y > 0) & (day >= first_day - gap) & (day <= last_day - gap)
    if not rows.any():
        return float("nan")
    seen_by = t0 + (day[rows] + gap) * _DAY
    lt = label_time[rows]
    return float(np.mean(~(lt <= seen_by)))  # a label that never arrives (NaN) counts as late


def pr_at_k(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    """Share of fraud among the `k` highest scores (ties broken by position); NaN for an empty day."""
    if len(y) == 0:
        return float("nan")
    top = np.argsort(-scores, kind="stable")[: max(1, min(k, len(y)))]
    return float(np.mean(y[top] > 0))


def auprc(scores: np.ndarray, y: np.ndarray) -> float:
    """Average precision of the day; NaN when the day has no fraud."""
    from sklearn.metrics import average_precision_score

    if len(y) == 0 or not (y > 0).any():
        return float("nan")
    return float(average_precision_score(y > 0, scores))


def plasticity_stability(
    days: np.ndarray,
    snapshots: dict[int, Any],
    day_eval: dict[int, tuple[Any, np.ndarray]],
    score_fn: Any,
    *,
    metric: str = "pr_at_k",
    k: int = 10,
) -> tuple[list[int], np.ndarray]:
    """The matrix over the sorted days in `snapshots`: `day_eval[i]` is (features, labels) of day i; `score_fn(snapshot, X)`."""
    order = sorted(snapshots)
    m = np.full((len(order), len(order)), np.nan)
    for a, i in enumerate(order):
        if i not in day_eval:
            continue
        X, y = day_eval[i]
        for b in range(a, len(order)):
            s = score_fn(snapshots[order[b]], X)
            m[a, b] = pr_at_k(s, y, k) if metric == "pr_at_k" else auprc(s, y)
    return order, m


def regret(matrix: np.ndarray, order: list[int], gap: int) -> np.ndarray:
    """Eq. 5 over the matrix of `plasticity_stability`; NaN outside the catastrophic triangle or when the reference is 0."""
    n = len(order)
    pos = {d: a for a, d in enumerate(order)}
    out = np.full((n, n), np.nan)
    for a, i in enumerate(order):
        ref_col = pos.get(i + gap)
        if ref_col is None:
            continue
        ref = matrix[a, ref_col]
        if not np.isfinite(ref) or ref <= 0:
            continue
        for b in range(ref_col + 1, n):
            out[a, b] = -(matrix[a, b] - ref) / ref
    return out


def summarise(matrix: np.ndarray, order: list[int], gap: int) -> dict[str, float]:
    """Mean accuracy on the plasticity band (diagonal to the gap-th diagonal) and mean regret over the catastrophic triangle."""
    n = len(order)
    band = [matrix[a, b] for a in range(n) for b in range(a, min(n, a + gap + 1))]
    r = regret(matrix, order, gap)
    band_v = np.array(band, dtype="float64")
    return {
        "plasticity_mean": float(np.nanmean(band_v)) if np.isfinite(band_v).any() else float("nan"),
        "diagonal_mean": float(np.nanmean(np.diag(matrix))) if np.isfinite(np.diag(matrix)).any() else float("nan"),
        "regret_mean": float(np.nanmean(r)) if np.isfinite(r).any() else float("nan"),
        "regret_cells": float(np.isfinite(r).sum()),
    }


def run_drift(
    det: Any,
    X: pd.DataFrame,
    times: pd.Series,
    y: np.ndarray,
    *,
    first_day: int,
    last_day: int,
    metric: str = "pr_at_k",
    k: int = 10,
) -> dict[str, Any]:
    """Replay days `first_day`..`last_day` on a fitted detector and build its matrix and regret.

    `X`, `times` and `y` describe every labelled event of the stream after the detector's training window (and the part of the
    window within the gap): on day t the detector absorbs the labels of day t - gap (if it has not yet), and its weights are
    snapshotted before day t is scored. `y` is the final label of each event.
    """
    gap = det.gap_days
    day = day_index(times, det._t0)  # noqa: SLF001
    snapshots: dict[int, Any] = {}
    day_eval: dict[int, tuple[Any, np.ndarray]] = {}
    for t in range(first_day, last_day + 1):
        u = t - gap
        if u > det._trained_through and det.strategy != "batch":  # noqa: SLF001
            rows = day == u
            if rows.any():
                det.step(X[rows], y[rows], day=u)
            else:
                det._trained_through = u  # noqa: SLF001
        snapshots[t] = det.snapshot()
        rows = day == t
        if rows.any():
            day_eval[t] = (X[rows], y[rows])
    order, m = plasticity_stability(day, snapshots, day_eval, det.score_with, metric=metric, k=k)
    r = regret(m, order, gap)
    return {"days": order, "matrix": m, "regret": r, **summarise(m, order, gap)}
