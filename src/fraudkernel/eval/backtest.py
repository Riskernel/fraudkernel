"""Run a baseline under the naive and the honest protocol and report fraud-team metrics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema

from . import metrics as M
from .splits import Split, honest_split, random_split


def run_split(
    df: pd.DataFrame,
    X: pd.DataFrame,
    split: Split,
    baseline: Any,
    *,
    budget: float = 0.01,
    schema: Schema = DEFAULT_SCHEMA,
    timing_events: int = 0,
) -> dict[str, float | str]:
    """Fit on ``split.train_idx`` with visible labels, score ``split.test_idx``, compute metrics."""
    model = baseline() if isinstance(baseline, type) or not hasattr(baseline, "fit") else baseline
    X_tr, X_te = X.iloc[split.train_idx], X.iloc[split.test_idx]
    model.fit(X_tr, split.y_train)
    score = np.asarray(model.score(X_te), dtype="float64")
    d_te = df.iloc[split.test_idx]
    y = split.y_test
    row: dict[str, float | str] = {
        "baseline": model.name,
        "protocol": split.protocol,
        "n_train": len(split.train_idx),
        "n_test": len(split.test_idx),
        "test_fraud": int(y.sum()),
        "auc": M.auc(y, score),
        "recall_at_budget": M.recall_at_budget(y, score, budget),
        "dollar_recall": M.dollar_recall(y, score, d_te[schema.amount].to_numpy(), budget),
        "fp_per_tp": M.fp_per_tp(y, score, budget),
    }
    if schema.typology in d_te.columns:
        for k, v in M.recall_by_typology(y, score, d_te[schema.typology].to_numpy(), budget).items():
            row[f"recall[{k}]"] = v
    if timing_events:
        row["score_us_median"] = M.per_event_scoring_time(model.score, X_te, timing_events)["median_us"]
    return row


def compare_protocols(
    df: pd.DataFrame,
    X: pd.DataFrame,
    baselines: list[Callable[[], object]],
    *,
    budget: float = 0.01,
    seed: int = 0,
    train_frac: float = 0.6,
    schema: Schema = DEFAULT_SCHEMA,
    timing_events: int = 0,
) -> pd.DataFrame:
    """One row per (baseline, protocol). ``naive_random`` is the creditcard.csv recipe."""
    splits = [
        random_split(df, test_size=1 - train_frac, seed=seed, schema=schema),
        honest_split(df, train_frac=train_frac, schema=schema),
    ]
    rows = [
        run_split(df, X, s, b, budget=budget, schema=schema, timing_events=timing_events)
        for b in baselines
        for s in splits
    ]
    return pd.DataFrame(rows)
