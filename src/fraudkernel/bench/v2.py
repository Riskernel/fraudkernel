"""``fk-bench-v2``: the v1 task plus the metrics a production team asks for next.

Same worlds, seeds, event count, split and alert budget as ``fk-bench-v1`` (:mod:`fraudkernel.bench`), so every v1 number is a
subset of a v2 result. v2 adds:

- recall at a fixed false-positive rate (0.1% and 1% of legitimate test rows may alert),
  :func:`fraudkernel.eval.metrics.recall_at_fpr`;
- drift degradation: recall at the alert budget in the last of four equal-time test windows divided by the first, with no
  retraining. Each window has its own queue (the top 1% of that window's rows), so the number isolates how the detector's
  ranking holds up, not how many alerts a window happens to draw;
- reason-code coverage and stability. They are null (never a filled-in number) for a detector that does not implement
  ``explain``;
- median and p99 time to score one event (the timing block of a result file; machine dependent, never compared across machines).

Every statistic carries a 95% percentile bootstrap interval with the v1 cluster rule (whole fraud cases and whole accounts are
resampled). The four-window edges are fixed on the full test set, so they do not move between resamples.

Scenarios: v2 keeps v1's four. ``credit_bust_out`` and ``refund_abuse`` joined the simulator after the four headline worlds
(docs/design.md section 3.7) and no record says why they stayed out of v1, so adding them is a spec change that needs a recorded
reason and a new version string; none is recorded, so they are not in v2.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..eval import metrics as M
from ..eval.stats import bootstrap_ci
from ..features.schema import to_seconds
from ..schema import STAT_METRICS, V2_METRICS
from . import SPEC as V1_SPEC
from . import _world, cluster_ids

VERSION = "fk-bench-v2"
FPR_LEVELS: tuple[float, ...] = (0.001, 0.01)
DRIFT_WINDOWS = 4
SPEC: dict[str, Any] = {
    **{k: v for k, v in V1_SPEC.items() if k not in ("version", "metrics")},
    "version": VERSION,
    "metrics": V2_METRICS,
    "fpr_levels": FPR_LEVELS,
    "drift_windows": DRIFT_WINDOWS,
    "drift": "recall_at_budget in the last of 4 equal-time test windows over the first, per-window queue, no retraining",
    "explain_metrics": "null for a detector without explain; never a filled number",
}

__all__ = ["DRIFT_WINDOWS", "FPR_LEVELS", "SPEC", "VERSION", "extra_metrics", "spec", "window_ids"]


def spec() -> Mapping[str, Any]:
    """The frozen fk-bench-v2 task definition."""
    return SPEC


def window_ids(event_time: pd.Series, k: int = DRIFT_WINDOWS) -> np.ndarray:
    """Equal-time window index (0 to k-1) of each row: the span from first to last row is cut into k equal slices."""
    t = np.asarray(to_seconds(event_time), dtype="float64")
    edges = np.linspace(t.min(), t.max(), k + 1)
    return np.clip(np.searchsorted(edges[1:-1], t, side="right"), 0, k - 1)


def _drift(y: np.ndarray, s: np.ndarray, w: np.ndarray, budget: float) -> float:
    vals = [M.recall_at_budget(y[w == i], s[w == i], budget) if (w == i).any() else float("nan") for i in range(DRIFT_WINDOWS)]
    return M.drift_degradation(vals)


def extra_metrics(
    scenario: str,
    seed: int,
    scores: np.ndarray,
    *,
    metrics: Sequence[str],
    n_events: int,
    n_boot: int,
    explain: Callable[[np.ndarray], list[list[Any]]] | None = None,
    explain_stability: Callable[[np.ndarray], float] | None = None,
) -> dict[str, dict[str, float]]:
    """The v2-only statistics asked for in ``metrics``, each as ``{estimate, lo, hi, n_valid}`` (NaN where undefined).

    ``scores`` is one value per test row, as for :func:`fraudkernel.bench.score`. ``explain(alert_rows)`` returns one list of
    reason codes per alerted row (its argument is the integer positions of the alerted test rows);
    ``explain_stability(alert_rows)``
    returns the mean Jaccard of the codes under input noise. Leave both None for a detector without explanations: the two
    reason-code metrics then come back all-NaN.
    """
    df, sp = _world(scenario, seed, n_events)
    d_te = df.iloc[sp.test_idx]
    y = np.asarray(sp.y_test)
    arr = np.asarray(scores, dtype="float64")
    b = float(SPEC["budget"])
    kw = {"n_boot": n_boot, "seed": seed, "cluster": cluster_ids(d_te)}
    nan = {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_valid": 0}
    out: dict[str, dict[str, float]] = {}
    for m in metrics:
        if m not in STAT_METRICS or m in V1_SPEC["metrics"]:
            continue
        if m.startswith("recall_at_fpr_"):
            f = float(m.rsplit("_", 1)[1])
            out[m] = bootstrap_ci(lambda yy, ss, f=f: M.recall_at_fpr(yy, ss, f), y, arr, **kw)
        elif m == "drift_degradation":
            w = window_ids(d_te["event_time"])
            out[m] = bootstrap_ci(lambda yy, ss, ww: _drift(yy, ss, ww, b), y, arr, w, **kw)
        elif m == "reason_code_coverage":
            if explain is None:
                out[m] = dict(nan)
                continue
            rows = np.flatnonzero(M.alert_mask(arr, b))
            has = np.array([len(r) > 0 for r in explain(rows)], dtype="float64")
            out[m] = bootstrap_ci(lambda h: float(np.mean(h)) if len(h) else float("nan"), has, n_boot=n_boot, seed=seed)
        elif m == "reason_code_stability":
            if explain_stability is None:
                out[m] = dict(nan)
                continue
            est = float(explain_stability(np.flatnonzero(M.alert_mask(arr, b))))
            out[m] = {"estimate": est, "lo": float("nan"), "hi": float("nan"), "n_valid": 1}  # one pass, no interval
    return out
