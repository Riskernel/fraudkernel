"""Reason codes from tree contributions plus model-agnostic attribution and SAR/SR 11-7 dossiers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..schema import ReasonCode
from .agnostic import explain_permutation_local, explain_rules, format_sar_dossier
from .contributions import booster_of, reason_codes, tree_contributions
from .contributions import explain_detector as _explain_tree_detector
from .table import ReasonTable, ReasonTableRule, default_code

__all__ = [
    "ReasonTable",
    "ReasonTableRule",
    "booster_of",
    "default_code",
    "explain_detector",
    "explain_permutation_local",
    "explain_rules",
    "format_sar_dossier",
    "reason_codes",
    "tree_contributions",
]


def explain_detector(
    detector: Any,
    batch: Any,
    top_k: int = 3,
    table: ReasonTable | None = None,
    *,
    allow_agnostic: bool = False,
    baseline: pd.DataFrame | Mapping[str, float] | None = None,
) -> list[list[ReasonCode]]:
    """Reason codes for a fitted detector on a score view (``batch.X`` is the feature frame).

    By default (``allow_agnostic=False``), delegates directly to LightGBM tree contributions and raises
    ``NotImplementedError`` for non-LightGBM detectors (preserving the existing contract). With
    ``allow_agnostic=True``, falls back deterministically to :func:`explain_rules` for ``HandRules`` or
    :func:`explain_permutation_local` for any other tabular detector.
    """
    try:
        return _explain_tree_detector(detector, batch, top_k=top_k, table=table)
    except NotImplementedError:
        if not allow_agnostic:
            raise
    X = getattr(batch, "X", None)
    if X is None:
        raise ValueError("explanations need the point-in-time feature frame (ScoreView.X is None)")
    inner = getattr(detector, "inner", detector)
    if all(hasattr(inner, attr) for attr in ("velocity_1h", "big_amount", "fan_in", "jump")):
        return explain_rules(
            X,
            velocity_1h=float(inner.velocity_1h),
            big_amount=float(inner.big_amount),
            fan_in=float(inner.fan_in),
            jump=float(inner.jump),
            top_k=top_k,
            table=table,
        )

    def _score_df(frame: pd.DataFrame) -> np.ndarray:
        if hasattr(inner, "score") and not hasattr(inner, "requires"):
            return np.asarray(inner.score(frame), dtype="float64")
        # Duck-type a ScoreView-like namespace without importing fraudkernel.detectors (preserves L1 layering).
        view_cls = type(batch)
        return np.asarray(
            detector.score(
                view_cls(
                    events=batch.events,
                    X=frame,
                    graph=getattr(batch, "graph", None),
                    sequences=getattr(batch, "sequences", None),
                )
            ),
            dtype="float64",
        )

    return explain_permutation_local(_score_df, X, baseline=baseline, top_k=top_k, table=table)
