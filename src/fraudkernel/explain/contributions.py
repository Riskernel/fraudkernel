"""Reason codes from LightGBM tree contributions (exact per-feature shares of the raw model score)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..schema import ReasonCode
from .table import ReasonTable

__all__ = ["booster_of", "explain_detector", "reason_codes", "tree_contributions"]


def booster_of(model: Any) -> Any:
    """The LightGBM ``Booster`` inside a detector, an adapter, a baseline model or a scikit-learn style wrapper.

    Looks through ``inner`` (a detector adapter), ``model`` (a baseline), then ``booster_`` / ``booster``. Raises
    ``NotImplementedError`` when there is none (for example the scikit-learn fallback model or a rule engine).
    """
    seen = 0
    obj = model
    while obj is not None and seen < 6:
        seen += 1
        if hasattr(obj, "feature_importance") and hasattr(obj, "predict"):  # a LightGBM Booster
            return obj
        for attr in ("booster_", "booster", "inner", "model"):
            nxt = getattr(obj, attr, None)
            if nxt is not None:
                obj = nxt
                break
        else:
            break
    raise NotImplementedError(
        "reason codes need a LightGBM model (tree contributions); this model has none "
        "(the scikit-learn fallback and rule engines are not supported)"
    )


def tree_contributions(booster: Any, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-feature contributions to the raw score, and the bias: each row's contributions plus bias equal its raw margin.

    The matrix is the same one the model scores (``X.to_numpy("float64")``, NaN left as NaN). Columns are named from ``X``.
    """
    arr = X.to_numpy("float64")
    n_model = booster.num_feature() if hasattr(booster, "num_feature") else arr.shape[1]
    if n_model != arr.shape[1]:
        raise ValueError(f"the model was trained on {n_model} features but X has {arr.shape[1]} columns")
    raw = np.asarray(booster.predict(arr, pred_contrib=True), dtype="float64")
    if raw.ndim != 2 or raw.shape[1] != arr.shape[1] + 1:
        raise ValueError(
            f"tree contributions have shape {raw.shape} for {arr.shape[1]} features; "
            "only single-output (binary) models are supported and X must have the training columns"
        )
    return pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index), raw[:, -1]


def reason_codes(booster: Any, X: pd.DataFrame, top_k: int = 3, table: ReasonTable | None = None) -> list[list[ReasonCode]]:
    """The strongest reasons each row looks risky: up to ``top_k`` features that push its score up, strongest first.

    Only positive contributions count. Ties break by feature name, so the output is deterministic. A feature with no
    ``table`` entry gets the fallback code made from its name.
    """
    if top_k < 0:
        raise ValueError("top_k must be zero or more")
    table = table if table is not None else ReasonTable()
    if len(X) == 0 or top_k == 0:
        return [[] for _ in range(len(X))]
    contrib, _ = tree_contributions(booster, X)
    names = [str(c) for c in contrib.columns]
    by_name = sorted(range(len(names)), key=lambda i: (names[i], i))  # stable name order, then a stable sort on size
    C = contrib.to_numpy()[:, by_name]
    order = np.argsort(-C, axis=1, kind="stable")[:, :top_k]
    meta = [table.lookup(names[j]) for j in by_name]
    out: list[list[ReasonCode]] = []
    for i in range(C.shape[0]):
        row: list[ReasonCode] = []
        for j in order[i]:
            v = float(C[i, j])
            if not v > 0.0:
                break  # sorted descending: nothing after this pushes the score up
            code, desc = meta[j]
            row.append(ReasonCode(code=code, feature=names[by_name[j]], contribution=v, description=desc))
        out.append(row)
    return out


def explain_detector(detector: Any, batch: Any, top_k: int = 3, table: ReasonTable | None = None) -> list[list[ReasonCode]]:
    """Reason codes for a fitted detector on a score view (``batch.X`` is the feature frame).

    Works on a ``FitScoreAdapter`` wrapping the LightGBM baseline (also after save and load). A model fitted on a single
    class learned nothing, so every row gets an empty list. Detectors do not override ``explain`` themselves: the
    benchmark runner switches on explanation metrics for a detector that does, so this function is the explain entry point.
    """
    X = getattr(batch, "X", None)
    if X is None:
        raise ValueError("explanations need the point-in-time feature frame (ScoreView.X is None)")
    inner = getattr(detector, "inner", detector)
    if getattr(inner, "_constant", None) is not None:
        return [[] for _ in range(len(X))]
    if getattr(inner, "_keep", None) is not None:
        raise NotImplementedError("reason codes need LightGBM; this model is the scikit-learn fallback")
    return reason_codes(booster_of(inner), X, top_k=top_k, table=table)
