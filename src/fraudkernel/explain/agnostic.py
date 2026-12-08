"""Model-agnostic deterministic reason codes and structured SAR/SR 11-7 alert dossiers.

Complements :mod:`fraudkernel.explain.contributions` (exact LightGBM tree contributions) for rule engines, scikit-learn
estimators, outlier detectors, online learners and custom models, with zero extra dependencies and zero randomness.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..schema import Event, ReasonCode, Score
from .table import ReasonTable

__all__ = ["explain_permutation_local", "explain_rules", "format_sar_dossier"]


def _format_top_reasons(
    contrib: np.ndarray,
    names: list[str],
    top_k: int,
    table: ReasonTable,
) -> list[list[ReasonCode]]:
    """Convert a ``(n_rows, n_features)`` matrix of contributions into top-k positive :class:`ReasonCode` lists."""
    if top_k < 0:
        raise ValueError("top_k must be zero or more")
    n_rows = contrib.shape[0]
    if n_rows == 0 or top_k == 0 or len(names) == 0:
        return [[] for _ in range(n_rows)]
    by_name = sorted(range(len(names)), key=lambda i: (names[i], i))
    ordered = np.nan_to_num(contrib[:, by_name], nan=0.0, posinf=0.0, neginf=0.0)
    k = min(top_k, len(by_name))
    top_idx = np.argsort(-ordered, axis=1, kind="stable")[:, :k]
    meta = [table.lookup(names[j]) for j in by_name]
    out: list[list[ReasonCode]] = []
    for i in range(n_rows):
        row: list[ReasonCode] = []
        for j in top_idx[i]:
            val = float(ordered[i, j])
            if not val > 0.0:
                break
            code, desc = meta[j]
            row.append(ReasonCode(code=code, feature=names[by_name[j]], contribution=val, description=desc))
        out.append(row)
    return out


def explain_rules(
    X: pd.DataFrame,
    *,
    velocity_1h: float = 5.0,
    big_amount: float = 1000.0,
    fan_in: float = 3.0,
    jump: float = 5.0,
    top_k: int = 3,
    table: ReasonTable | None = None,
) -> list[list[ReasonCode]]:
    """Exact deterministic rule-hit attribution matching the built-in ``HandRules`` scoring logic.

    Each triggered rule contributes its weight (``2.0`` for trailing known fraud, ``1.0`` for velocity, new high-amount
    entity, entity fan-in and amount-ratio jump) attributed to the specific column that attained the maximum trigger.
    """
    if top_k < 0:
        raise ValueError("top_k must be zero or more")
    tbl = table if table is not None else ReasonTable()
    n = len(X)
    if n == 0 or top_k == 0:
        return [[] for _ in range(n)]

    names = [str(c) for c in X.columns]
    col_pos = {c: i for i, c in enumerate(names)}
    contrib = np.zeros((n, len(names)), dtype="float64")

    def _attribute_max(cols: list[str], threshold: float, weight: float) -> None:
        if not cols:
            return
        vals = X[cols].fillna(-np.inf).to_numpy("float64")
        best_j = np.argmax(vals, axis=1)
        best_v = vals[np.arange(n), best_j]
        hit = np.flatnonzero(best_v >= threshold)
        for row_i in hit.tolist():
            c_idx = col_pos[cols[int(best_j[row_i])]]
            contrib[row_i, c_idx] += weight

    _attribute_max([c for c in names if c.endswith("_cnt_1h")], velocity_1h, 1.0)
    _attribute_max([c for c in names if "_distinct_" in c], fan_in, 1.0)
    _attribute_max([c for c in names if c.endswith("_amt_ratio")], jump, 1.0)
    _attribute_max([c for c in names if c.endswith("_known_fraud")], 1.0, 2.0)

    new_cols = [c for c in names if c.endswith("_n_prior")]
    if new_cols and "amount" in col_pos:
        new_min = X[new_cols].fillna(1.0).min(axis=1).to_numpy("float64")
        amt = X["amount"].fillna(0.0).to_numpy("float64")
        hit = np.flatnonzero((amt >= big_amount) & (new_min < 1.0))
        contrib[hit, col_pos["amount"]] += 1.0

    return _format_top_reasons(contrib, names, top_k, tbl)


def explain_permutation_local(
    score_fn: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    baseline: pd.DataFrame | Mapping[str, float] | None = None,
    *,
    top_k: int = 3,
    table: ReasonTable | None = None,
) -> list[list[ReasonCode]]:
    """Deterministic local feature attribution via vectorised baseline substitution (leave-one-feature-out).

    For each feature ``j``, replaces column ``j`` in ``X`` with its reference value (the column median from ``baseline``,
    or from ``X`` itself when omitted) and measures ``score(X) - score(X_masked_j)``. Positive values mean the observed
    feature value increased the risk score relative to the reference baseline. Works for any tabular scorer.
    """
    if top_k < 0:
        raise ValueError("top_k must be zero or more")
    tbl = table if table is not None else ReasonTable()
    n = len(X)
    if n == 0 or top_k == 0:
        return [[] for _ in range(n)]

    names = [str(c) for c in X.columns]
    if isinstance(baseline, Mapping):
        ref = {c: float(baseline.get(c, 0.0)) for c in names}
    else:
        src = baseline if isinstance(baseline, pd.DataFrame) and len(baseline) > 0 else X
        ref = {}
        for c in names:
            if c in src.columns:
                vals = pd.to_numeric(src[c], errors="coerce").to_numpy("float64")
                fin = vals[np.isfinite(vals)]
                ref[c] = float(np.median(fin)) if fin.size else 0.0
            else:
                ref[c] = 0.0

    base_scores = np.asarray(score_fn(X), dtype="float64")
    if base_scores.shape != (n,):
        raise ValueError(f"score_fn must return shape ({n},), got {base_scores.shape}")

    contrib = np.zeros((n, len(names)), dtype="float64")
    for j, col in enumerate(names):
        masked = X.copy()
        masked[col] = ref[col]
        masked_scores = np.asarray(score_fn(masked), dtype="float64")
        contrib[:, j] = base_scores - masked_scores

    return _format_top_reasons(contrib, names, top_k, tbl)


def format_sar_dossier(
    event: Event | Mapping[str, Any],
    score: Score,
    *,
    decision: Any = None,
    ring_context: Mapping[str, Any] | None = None,
    regulatory_regime: str = "SR 11-7 / FinCEN SAR",
) -> dict[str, Any]:
    """Build a deterministic, structured compliance alert dossier (JSON-ready dict plus Markdown summary).

    Contains no raw personal identifiers (entity ids and hashed attributes only) and requires no external model.
    """
    ev = event.model_dump(mode="json") if isinstance(event, Event) else dict(event)
    event_id = ev.get("event_id")
    event_time = str(ev.get("event_time", ""))
    account_id = ev.get("account_id")
    rail = str(ev.get("rail", "unknown"))
    event_type = str(ev.get("event_type", "unknown"))
    amount = float(ev.get("amount", 0.0))

    if decision is None:
        action = "review"
        threshold = None
    elif isinstance(decision, Mapping):
        action = str(decision.get("action", "review"))
        threshold = decision.get("threshold")
    else:
        action = str(getattr(decision, "action", "review"))
        threshold = getattr(decision, "threshold", None)

    reasons = [
        {
            "code": r.code,
            "feature": r.feature,
            "contribution": round(float(r.contribution), 6),
            "description": r.description,
        }
        for r in score.reasons
    ]
    ring = {str(k): v for k, v in (ring_context or {}).items()}

    if reasons:
        top_text = ", ".join(
            f"{r['code']} ({r['description']})" if r["description"] else f"{r['code']} [{r['feature']}]" for r in reasons
        )
    else:
        top_text = "no positive feature attributions recorded"

    ring_note = ""
    if ring:
        parts = [f"{k}={v}" for k, v in sorted(ring.items())]
        ring_note = " Network context: " + ", ".join(parts) + "."

    narrative = (
        f"Event {event_id} on account {account_id} ({event_type} via {rail}, amount ${amount:,.2f} at {event_time}) "
        f"scored {score.score:.4f} under model {score.model_version}, resulting in action '{action}'. "
        f"Primary risk drivers: {top_text}.{ring_note}"
    )

    md_lines = [
        f"### Alert Dossier: Event `{event_id}`",
        f"- **Regime:** {regulatory_regime}",
        f"- **Account:** `{account_id}` | **Rail:** `{rail}` | **Type:** `{event_type}` | **Amount:** `${amount:,.2f}`",
        f"- **Event time:** `{event_time}`",
        f"- **Score:** `{score.score:.4f}` | **Action:** `{action}`"
        + (f" (threshold `{float(threshold):.4f}`)" if threshold is not None else ""),
        f"- **Model:** `{score.model_version}`" + (f" | **Policy:** `{score.policy_version}`" if score.policy_version else ""),
        "",
        "#### Top Risk Drivers",
    ]
    if reasons:
        md_lines.append("| Code | Feature | Contribution | Description |")
        md_lines.append("|---|---|---|---|")
        for r in reasons:
            desc = r["description"] or "-"
            md_lines.append(f"| `{r['code']}` | `{r['feature']}` | `{r['contribution']:.4f}` | {desc} |")
    else:
        md_lines.append("_No positive feature attributions available._")

    if ring:
        md_lines.append("")
        md_lines.append("#### Entity Ring Context")
        for k, v in sorted(ring.items()):
            md_lines.append(f"- `{k}`: `{v}`")

    md_lines.append("")
    md_lines.append("#### Summary")
    md_lines.append(narrative)

    return {
        "dossier_version": 1,
        "regulatory_regime": regulatory_regime,
        "event_id": event_id,
        "event_time": event_time,
        "account_id": account_id,
        "rail": rail,
        "event_type": event_type,
        "amount": amount,
        "risk_score": float(score.score),
        "model_version": score.model_version,
        "policy_version": score.policy_version,
        "recommended_action": action,
        "decision_threshold": None if threshold is None else float(threshold),
        "top_reasons": reasons,
        "ring_context": ring,
        "narrative": narrative,
        "markdown": "\n".join(md_lines),
    }
