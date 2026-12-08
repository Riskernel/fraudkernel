"""Detectors: one contract (views in, scores out), a registry, an adapter for plain fit/score models, the reference baselines."""

from __future__ import annotations

from .adapter import FitScoreAdapter
from .base import BaseDetector, LeakageError, ScoreView, TrainView
from .ecosystem import (
    CatBoostDetector,
    GraphRingGBMDetector,
    PyODDetectorAdapter,
    RiverStreamingAdapter,
    SklearnDetectorAdapter,
    XGBoostDetector,
)
from .registry import entry_point_errors, get, list_detectors, register, unregister
from .views import build_score_view, build_train_view, build_views, check_requirements

__all__ = [
    "BaseDetector",
    "CatBoostDetector",
    "FitScoreAdapter",
    "GraphRingGBMDetector",
    "LeakageError",
    "PyODDetectorAdapter",
    "RiverStreamingAdapter",
    "ScoreView",
    "SklearnDetectorAdapter",
    "TrainView",
    "XGBoostDetector",
    "build_score_view",
    "build_train_view",
    "build_views",
    "check_requirements",
    "entry_point_errors",
    "get",
    "list_detectors",
    "register",
    "unregister",
]
