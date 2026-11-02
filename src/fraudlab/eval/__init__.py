"""Honest backtesting for fraud models."""

from .backtest import compare_protocols, run_split
from .metrics import (
    alert_mask,
    auc,
    dollar_recall,
    fp_per_tp,
    per_event_scoring_time,
    recall_at_budget,
    recall_by_typology,
)
from .splits import Split, honest_split, random_split

__all__ = [
    "Split",
    "alert_mask",
    "auc",
    "compare_protocols",
    "dollar_recall",
    "fp_per_tp",
    "honest_split",
    "per_event_scoring_time",
    "random_split",
    "recall_at_budget",
    "recall_by_typology",
    "run_split",
]
