"""Rolling and expanding-window backtests: retrain on the past, score the next window, repeat."""

from __future__ import annotations

from typing import Any

import pandas as pd

from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema, to_seconds

from .backtest import run_split
from .splits import honest_split

_DAY = 86_400.0


def _backtest(
    df: pd.DataFrame,
    X: pd.DataFrame,
    baseline: Any,
    *,
    mode: str,
    test_days: float,
    n_windows: int,
    min_train_days: float,
    train_days: float | None,
    gap_days: float,
    budget: float,
    schema: Schema,
) -> pd.DataFrame:
    if test_days <= 0 or n_windows < 1 or min_train_days <= 0:
        raise ValueError("test_days, n_windows and min_train_days must be positive")
    if mode == "rolling" and (train_days is None or train_days <= 0):
        raise ValueError("rolling backtest needs train_days > 0")
    t = to_seconds(df[schema.time])
    if t.size == 0:
        raise ValueError("empty frame")
    t0, t1 = float(t.min()), float(t.max())
    rows = []
    for k in range(n_windows):
        cutoff = t0 + (min_train_days + k * test_days) * _DAY
        test_start = cutoff + gap_days * _DAY
        test_end = test_start + test_days * _DAY
        if test_start >= t1:
            break
        start = None if mode == "expanding" else cutoff - float(train_days) * _DAY  # type: ignore[arg-type]
        try:
            split = honest_split(df, cutoff=cutoff, gap=gap_days * _DAY, test_end=test_end, train_start=start, schema=schema)
        except ValueError:
            continue  # an empty train or test window is skipped, not faked
        row = run_split(df, X, split, baseline, budget=budget, schema=schema)
        row.update(window=k, mode=mode, train_end_day=(cutoff - t0) / _DAY, test_end_day=(min(test_end, t1) - t0) / _DAY)
        rows.append(row)
    if not rows:
        raise ValueError("no window had both train and test events; shorten min_train_days or test_days")
    out = pd.DataFrame(rows)
    return out[["window", "mode", *[c for c in out.columns if c not in ("window", "mode")]]]


def expanding_backtest(
    df: pd.DataFrame,
    X: pd.DataFrame,
    baseline: Any,
    *,
    test_days: float = 14,
    n_windows: int = 6,
    min_train_days: float = 60,
    gap_days: float = 0,
    budget: float = 0.01,
    schema: Schema = DEFAULT_SCHEMA,
) -> pd.DataFrame:
    """Train on everything before each cutoff, test on the next ``test_days``; the cutoff advances each window.

    Labels follow the honest protocol: a training label counts only if it had arrived by the
    cutoff. One row per window (windows without train or test events are skipped).
    """
    return _backtest(df, X, baseline, mode="expanding", test_days=test_days, n_windows=n_windows,
                     min_train_days=min_train_days, train_days=None, gap_days=gap_days, budget=budget, schema=schema)  # fmt: skip


def rolling_backtest(
    df: pd.DataFrame,
    X: pd.DataFrame,
    baseline: Any,
    *,
    train_days: float = 60,
    test_days: float = 14,
    n_windows: int = 6,
    min_train_days: float | None = None,
    gap_days: float = 0,
    budget: float = 0.01,
    schema: Schema = DEFAULT_SCHEMA,
) -> pd.DataFrame:
    """Like :func:`expanding_backtest`, but training only sees the last ``train_days`` before each cutoff."""
    return _backtest(df, X, baseline, mode="rolling", test_days=test_days, n_windows=n_windows,
                     min_train_days=min_train_days or train_days, train_days=train_days, gap_days=gap_days,
                     budget=budget, schema=schema)  # fmt: skip


__all__ = ["expanding_backtest", "rolling_backtest"]
