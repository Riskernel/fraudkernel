"""The scored holdout behind ``fraudkernel audit --demo``: simulate, train on what was known, score the rest."""

from __future__ import annotations

import hashlib

import pandas as pd

__all__ = ["demo_digest", "demo_scores"]

DEMO_COLUMNS = ["event_time", "amount", "is_fraud", "observed_label", "label_time"]


def demo_digest(table: pd.DataFrame) -> str:
    """SHA-256 of the table written as CSV, so a demo report's provenance ties to the exact scores it graded."""
    return hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()


def demo_scores(seed: int = 0, n_events: int = 60_000, scenario: str = "cnp_card_testing") -> pd.DataFrame:
    """Simulate ``scenario``, fit gradient boosting on the first 60% with only the labels known at the cutoff, score the rest.

    Returns the test rows with ``event_time``, ``amount``, ``is_fraud``, ``observed_label``, ``label_time`` and ``score``: the
    shape ``fraudkernel audit`` reads. Uses LightGBM when installed and scikit-learn's HistGradientBoosting otherwise
    (see :class:`fraudkernel.detectors.baselines.GradientBoosting`), so it needs no extras.
    """
    from . import make
    from .baselines import GradientBoosting
    from .eval import honest_split
    from .features import build_features

    df = make(scenario, seed=seed, n_events=n_events)
    X = build_features(df, include_raw=True)
    split = honest_split(df, train_frac=0.6)
    model = GradientBoosting(seed=seed).fit(X.iloc[split.train_idx], split.y_train)
    out = df.iloc[split.test_idx][DEMO_COLUMNS].copy()
    out["score"] = model.score(X.iloc[split.test_idx])
    return out
