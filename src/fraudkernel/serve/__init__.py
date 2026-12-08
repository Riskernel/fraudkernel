"""Serving: score one event over HTTP, keep alerts, log decisions, and show an operations screen.

The pieces that need no web framework (the scoring seam, the alert store, the decision log, the limits) import without the
`serve` extra. :func:`create_app` needs it (`pip install fraudkernel[serve]`) and is imported on first use.
"""

from __future__ import annotations

from typing import Any

from .bridge import BridgeAssessment, FraudKernelRiskBridge, score_to_agent_response
from .decision_log import DecisionLog
from .limits import LatencyWindow, RateLimiter
from .scoring import (
    DetectorScorer,
    EventTimeError,
    FeatureProvider,
    IncrementalFeatureProvider,
    Scorer,
    fit_demo_scorer,
)
from .service import DecisionService
from .store import AlertStore

__all__ = [
    "AlertStore",
    "BridgeAssessment",
    "DecisionLog",
    "DecisionService",
    "DetectorScorer",
    "EventTimeError",
    "FeatureProvider",
    "FraudKernelRiskBridge",
    "IncrementalFeatureProvider",
    "LatencyWindow",
    "RateLimiter",
    "Scorer",
    "create_app",
    "fit_demo_scorer",
    "score_to_agent_response",
]


def create_app(*args: Any, **kwargs: Any) -> Any:
    """Build the FastAPI app (see :func:`fraudkernel.serve.app.create_app`); imports the `serve` extra on first call."""
    try:
        from .app import create_app as _create
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("the HTTP service needs the serve extra: pip install 'fraudkernel[serve]'") from exc
    return _create(*args, **kwargs)
