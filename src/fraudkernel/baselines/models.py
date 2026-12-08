"""Backward-compatible home of the reference models; the classes now live in :mod:`fraudkernel.detectors.baselines`."""

from ..detectors.baselines import (
    GradientBoosting,
    GradientBoostingRaw,
    GradientBoostingTuned,
    HandRules,
    IsolationForestBaseline,
    default_baselines,
)

__all__ = [
    "GradientBoosting",
    "GradientBoostingRaw",
    "GradientBoostingTuned",
    "HandRules",
    "IsolationForestBaseline",
    "default_baselines",
]
