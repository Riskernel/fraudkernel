"""Honest backtesting for fraud models."""

from .backtest import compare_protocols, run_split
from .cases import case_recall, dollars_prevented_before_exit, time_to_first_alert
from .conformal import (
    CalibrationMethod,
    ConformalRiskController,
    ConformalSummary,
    MaturityCalibrator,
    estimate_maturity_share,
)
from .metrics import (
    alert_mask,
    auc,
    brier_score,
    calibration_table,
    dollar_recall,
    drift_degradation,
    expected_calibration_error,
    fp_per_tp,
    per_event_scoring_time,
    pr_auc,
    reason_code_coverage,
    reason_code_stability,
    recall_at_budget,
    recall_at_fpr,
    recall_by_typology,
)
from .queue import (
    ThresholdChoice,
    cost_optimal_threshold,
    daily_queue,
    daily_queue_recall,
    label_maturity_curve,
    recall_with_matured_labels,
)
from .slices import compare_scores_paired, score_drift_ks, score_drift_psi, slice_disparity, slice_metrics
from .splits import PROTOCOLS, Split, honest_split, random_split, same_test_splits
from .stats import bootstrap_ci
from .windows import expanding_backtest, rolling_backtest

__all__ = [
    "CalibrationMethod",
    "ConformalRiskController",
    "ConformalSummary",
    "MaturityCalibrator",
    "PROTOCOLS",
    "Split",
    "case_recall",
    "compare_scores_paired",
    "dollars_prevented_before_exit",
    "estimate_maturity_share",
    "same_test_splits",
    "score_drift_ks",
    "score_drift_psi",
    "slice_disparity",
    "slice_metrics",
    "time_to_first_alert",
    "ThresholdChoice",
    "alert_mask",
    "auc",
    "bootstrap_ci",
    "brier_score",
    "calibration_table",
    "compare_protocols",
    "cost_optimal_threshold",
    "daily_queue",
    "daily_queue_recall",
    "dollar_recall",
    "drift_degradation",
    "expanding_backtest",
    "expected_calibration_error",
    "fp_per_tp",
    "honest_split",
    "label_maturity_curve",
    "per_event_scoring_time",
    "pr_auc",
    "random_split",
    "reason_code_coverage",
    "reason_code_stability",
    "recall_at_budget",
    "recall_at_fpr",
    "recall_by_typology",
    "recall_with_matured_labels",
    "rolling_backtest",
    "run_split",
]
