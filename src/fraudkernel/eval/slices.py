"""Score distribution drift (PSI, KS), segment slicing diagnostics, and paired champion-challenger comparisons."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from . import metrics as M
from .stats import bootstrap_ci

__all__ = [
    "compare_scores_paired",
    "score_drift_ks",
    "score_drift_psi",
    "slice_disparity",
    "slice_metrics",
]


def _finite_1d(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype="float64").ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return arr


def score_drift_psi(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Population Stability Index (PSI) comparing ``current`` scores against ``reference`` quantile bins.

    Returns ``psi``, ``status`` (``"stable"`` for ``< 0.10``, ``"moderate"`` for ``[0.10, 0.25)``, ``"significant"``
    for ``>= 0.25``), sample counts and per-bin shares. Bin edges come from ``reference`` quantiles so duplicate edges
    on discrete scores collapse cleanly without division by zero.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if eps <= 0:
        raise ValueError("eps must be positive")
    ref = _finite_1d(reference, "reference")
    cur = _finite_1d(current, "current")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return {
            "psi": 0.0,
            "status": "stable",
            "n_ref": int(ref.size),
            "n_cur": int(cur.size),
            "bins": [{"bin": 0, "lo": float(edges[0]), "hi": float(edges[0]), "ref_share": 1.0, "cur_share": 1.0, "psi": 0.0}],
        }
    interior = edges[1:-1]
    ref_idx = np.searchsorted(interior, ref, side="right")
    cur_idx = np.searchsorted(interior, cur, side="right")
    k = interior.size + 1
    ref_counts = np.bincount(ref_idx, minlength=k).astype("float64")
    cur_counts = np.bincount(cur_idx, minlength=k).astype("float64")
    ref_share = ref_counts / float(ref.size)
    cur_share = cur_counts / float(cur.size)
    r_safe = np.maximum(ref_share, eps)
    c_safe = np.maximum(cur_share, eps)
    contrib = (c_safe - r_safe) * np.log(c_safe / r_safe)
    psi = float(np.sum(contrib))
    status = "stable" if psi < 0.10 else ("moderate" if psi < 0.25 else "significant")
    bins = [
        {
            "bin": int(i),
            "lo": float(edges[i]),
            "hi": float(edges[i + 1]),
            "ref_share": float(ref_share[i]),
            "cur_share": float(cur_share[i]),
            "psi": float(contrib[i]),
        }
        for i in range(k)
    ]
    return {"psi": psi, "status": status, "n_ref": int(ref.size), "n_cur": int(cur.size), "bins": bins}


def _ks_pvalue_asymptotic(d: float, n1: int, n2: int) -> float:
    """Two-sided asymptotic Kolmogorov-Smirnov p-value using the alternating Jacobi theta series."""
    if d <= 0.0:
        return 1.0
    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam <= 0.0:
        return 1.0
    total = 0.0
    for j in range(1, 101):
        term = math.exp(-2.0 * (j * lam) ** 2)
        total += term if (j % 2 == 1) else -term
        if term < 1e-12:
            break
    return float(min(1.0, max(0.0, 2.0 * total)))


def score_drift_ks(reference: ArrayLike, current: ArrayLike) -> dict[str, float | int]:
    """Vectorised two-sample Kolmogorov-Smirnov statistic and asymptotic p-value between ``reference`` and ``current``."""
    ref = np.sort(_finite_1d(reference, "reference"))
    cur = np.sort(_finite_1d(current, "current"))
    both = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, both, side="right").astype("float64") / float(ref.size)
    cdf_cur = np.searchsorted(cur, both, side="right").astype("float64") / float(cur.size)
    stat = float(np.max(np.abs(cdf_ref - cdf_cur)))
    pval = _ks_pvalue_asymptotic(stat, int(ref.size), int(cur.size))
    return {"ks_stat": stat, "p_value": pval, "n_ref": int(ref.size), "n_cur": int(cur.size)}


def slice_metrics(
    y: ArrayLike,
    score: ArrayLike,
    slices: ArrayLike,
    *,
    amount: ArrayLike | None = None,
    budget: float = 0.01,
    min_rows: int = 20,
) -> pd.DataFrame:
    """Evaluate a score across segments under one shared global alert threshold.

    Every slice is graded using the global top-``budget`` alert mask (reflecting a single deployed threshold), showing
    which segments carry excess false-positive rates or missed fraud. Slices smaller than ``min_rows`` are skipped.
    """
    if not 0.0 < budget <= 1.0:
        raise ValueError("budget must be in (0, 1]")
    if min_rows < 1:
        raise ValueError("min_rows must be at least 1")
    yb = np.asarray(y).astype(bool)
    s = _finite_1d(score, "score")
    sl = np.asarray(slices, dtype=object)
    if not (yb.shape == s.shape == sl.shape):
        raise ValueError("y, score and slices must have the same length")
    amt = None if amount is None else _finite_1d(amount, "amount")
    if amt is not None and amt.shape != s.shape:
        raise ValueError("amount must have the same length as score")

    alerts = M.alert_mask(s, budget)
    labels = np.array(["(missing)" if pd.isna(v) else str(v) for v in sl], dtype=object)
    rows: list[dict[str, Any]] = []
    for name in sorted(set(labels.tolist())):
        m = labels == name
        n = int(m.sum())
        if n < min_rows:
            continue
        ym, sm, am = yb[m], s[m], alerts[m]
        n_pos = int(ym.sum())
        n_neg = n - n_pos
        n_alert = int(am.sum())
        tp = int((am & ym).sum())
        fp = n_alert - tp
        row: dict[str, Any] = {
            "slice": name,
            "n": n,
            "fraud": n_pos,
            "fraud_rate": float(n_pos / n),
            "alerts": n_alert,
            "alert_rate": float(n_alert / n),
            "fpr": float(fp / n_neg) if n_neg > 0 else float("nan"),
            "recall": float(tp / n_pos) if n_pos > 0 else float("nan"),
            "pr_auc": M.pr_auc(ym, sm) if (0 < n_pos < n) else float("nan"),
            "auc": M.auc(ym, sm) if (0 < n_pos < n) else float("nan"),
        }
        if amt is not None:
            amt_m = amt[m]
            tot_fraud = float(amt_m[ym].sum())
            row["dollar_recall"] = float(amt_m[am & ym].sum() / tot_fraud) if tot_fraud > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def slice_disparity(table: pd.DataFrame) -> dict[str, float | int | None]:
    """Summarise worst-to-best recall gap and FPR ratio across the rows of :func:`slice_metrics`."""
    if len(table) == 0:
        return {"n_slices": 0, "min_recall": None, "max_recall": None, "recall_gap": None, "max_fpr_ratio": None}
    rec = table["recall"].dropna().to_numpy("float64")
    fpr = table["fpr"].dropna().to_numpy("float64")
    pos_fpr = fpr[fpr > 0]
    ratio: float | None = None
    if pos_fpr.size >= 2:
        ratio = float(pos_fpr.max() / pos_fpr.min())
    elif fpr.size >= 2 and float(fpr.max()) == 0.0:
        ratio = 1.0
    return {
        "n_slices": int(len(table)),
        "min_recall": float(rec.min()) if rec.size else None,
        "max_recall": float(rec.max()) if rec.size else None,
        "recall_gap": float(rec.max() - rec.min()) if rec.size >= 2 else (0.0 if rec.size == 1 else None),
        "max_fpr_ratio": ratio,
    }


def _paired_metric(
    metric: Callable[..., float],
    y: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
    extra: tuple[np.ndarray, ...],
    *,
    n_boot: int,
    seed: int,
    cluster: np.ndarray | None,
) -> dict[str, Any]:
    est_a = float(metric(y, sa, *extra))
    est_b = float(metric(y, sb, *extra))
    ci_delta = bootstrap_ci(
        lambda yy, a, b, *ex: float(metric(yy, b, *ex)) - float(metric(yy, a, *ex)),
        y,
        sa,
        sb,
        *extra,
        n_boot=n_boot,
        seed=seed,
        cluster=cluster,
    )
    lo, hi = ci_delta["lo"], ci_delta["hi"]
    sig = bool(math.isfinite(lo) and math.isfinite(hi) and (lo > 0.0 or hi < 0.0))
    return {
        "champion": est_a,
        "challenger": est_b,
        "delta": ci_delta["estimate"],
        "lo": lo,
        "hi": hi,
        "n_valid": int(ci_delta["n_valid"]),
        "significant": sig,
    }


def compare_scores_paired(
    y: ArrayLike,
    score_a: ArrayLike,
    score_b: ArrayLike,
    *,
    amount: ArrayLike | None = None,
    budget: float = 0.01,
    n_boot: int = 200,
    seed: int = 0,
    cluster: ArrayLike | None = None,
) -> dict[str, Any]:
    """Paired Champion (``score_a``) versus Challenger (``score_b``) evaluation with cluster-bootstrapped deltas.

    Both models are graded on the exact same rows and bootstrap resamples, tightening confidence intervals on the
    difference ``challenger - champion`` for ``recall_at_budget``, ``pr_auc``, ``auc`` and (with ``amount``)
    ``dollar_recall``.
    """
    if not 0.0 < budget <= 1.0:
        raise ValueError("budget must be in (0, 1]")
    yb = np.asarray(y).astype(bool)
    sa = _finite_1d(score_a, "score_a")
    sb = _finite_1d(score_b, "score_b")
    if not (yb.shape == sa.shape == sb.shape):
        raise ValueError("y, score_a and score_b must have the same length")
    cl = None if cluster is None else np.asarray(cluster)
    if cl is not None and cl.shape[0] != yb.size:
        raise ValueError("cluster must have the same length as y")

    out: dict[str, Any] = {
        "budget": float(budget),
        "n": int(yb.size),
        "metrics": {
            "recall_at_budget": _paired_metric(
                lambda yy, ss: M.recall_at_budget(yy, ss, budget),
                yb,
                sa,
                sb,
                (),
                n_boot=n_boot,
                seed=seed,
                cluster=cl,
            ),
            "pr_auc": _paired_metric(M.pr_auc, yb, sa, sb, (), n_boot=n_boot, seed=seed + 1, cluster=cl),
            "auc": _paired_metric(M.auc, yb, sa, sb, (), n_boot=n_boot, seed=seed + 2, cluster=cl),
        },
    }
    if amount is not None:
        amt = _finite_1d(amount, "amount")
        if amt.shape != yb.shape:
            raise ValueError("amount must have the same length as y")
        out["metrics"]["dollar_recall"] = _paired_metric(
            lambda yy, ss, aa: M.dollar_recall(yy, ss, aa, budget),
            yb,
            sa,
            sb,
            (amt,),
            n_boot=n_boot,
            seed=seed + 3,
            cluster=cl,
        )
    return out
