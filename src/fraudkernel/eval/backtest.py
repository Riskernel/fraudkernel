"""Run a baseline under the naive and the honest protocol and report fraud-team metrics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema

from . import metrics as M
from .cases import case_recall, dollars_prevented_before_exit, time_to_first_alert
from .splits import PROTOCOLS, Split, honest_split, random_split, same_test_splits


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
    weight_col = schema.loss if schema.loss in d_te.columns else schema.amount
    row: dict[str, float | str] = {
        "baseline": model.name,
        "protocol": split.protocol,
        "n_train": len(split.train_idx),
        "n_test": len(split.test_idx),
        "test_fraud": int(y.sum()),
        "auc": M.auc(y, score),
        "pr_auc": M.pr_auc(y, score),
        "recall_at_budget": M.recall_at_budget(y, score, budget),
        "dollar_recall": M.dollar_recall(y, score, d_te[weight_col].to_numpy(), budget),
        "fp_per_tp": M.fp_per_tp(y, score, budget),
    }
    if schema.case in d_te.columns:
        alerts = M.alert_mask(score, budget)
        row["test_cases"] = int((d_te[schema.case] >= 0).pipe(lambda m: d_te.loc[m, schema.case].nunique()))
        row["case_recall"] = case_recall(d_te, alerts, schema=schema)
        ttfa = time_to_first_alert(d_te, alerts, schema=schema)
        row["time_to_first_alert_h"] = ttfa["median_hours"]
        row["case_within_1h"] = ttfa["share_within_1h"]
        row["case_within_24h"] = ttfa["share_within_24h"]
        row["case_before_exit"] = ttfa["share_before_exit"]
        row["dollars_stoppable"] = dollars_prevented_before_exit(d_te, alerts, schema=schema)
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
    same_test: bool = True,
    protocols: tuple[str, ...] = PROTOCOLS,
    maturity_days: float = 30.0,
) -> pd.DataFrame:
    """One row per (baseline, protocol).

    With ``same_test=True`` (default) every protocol is scored on the same final-period test rows and differs only in
    what training may see (see :func:`fraudkernel.eval.splits.same_test_splits`). ``same_test=False`` is the older
    comparison, kept as a secondary view: ``naive_random`` tests on a random 30% of all weeks and ``honest_time`` on the
    last 40% of time, so the two protocols are scored on different rows and the gap mixes in a test-window effect.
    """
    if same_test:
        allsp = same_test_splits(df, train_frac=train_frac, seed=seed, maturity_days=maturity_days, schema=schema)
        splits = [allsp[p] for p in protocols]
    else:
        splits = [
            random_split(df, test_size=1 - train_frac, seed=seed, schema=schema),
            honest_split(df, train_frac=train_frac, schema=schema),
        ]
    rows = [run_split(df, X, s, b, budget=budget, schema=schema, timing_events=timing_events) for b in baselines for s in splits]
    return pd.DataFrame(rows)
