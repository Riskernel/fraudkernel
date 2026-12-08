"""Compute every number in the audit report from a validated table."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.eval import metrics as M
from fraudkernel.eval import queue as Q
from fraudkernel.eval.conformal import ConformalRiskController
from fraudkernel.eval.slices import compare_scores_paired, score_drift_ks, score_drift_psi, slice_disparity, slice_metrics
from fraudkernel.eval.stats import bootstrap_ci
from fraudkernel.policy.optimizer import MultiActionCostModel, optimize_policy_thresholds
from fraudkernel.sim.costs import CostModel

from .data import AuditTable

_DAY = 86_400.0


@dataclass(frozen=True)
class AuditOptions:
    """Knobs of the audit. Cost defaults are illustrative; pass your own."""

    budget: float = 0.01  # share of events the team can review (used for non-daily views)
    queue_per_day: int | None = None  # analyst capacity per day; None = ``budget`` x mean daily volume
    test_frac: float = 0.3  # share held out in the random and latest-period views
    window_days: int = 7
    n_boot: int = 1000
    seed: int = 0
    cost: CostModel = CostModel()
    loss_rate: float = 1.0  # share of an alerted fraud's amount you stop (1.0 = blocked before the money leaves)
    capacity_per_day: int | None = None  # analyst capacity for the cost-optimal threshold; None = the daily queue
    max_label_age_days: int = 120
    conformal_decline_fpr: float = 0.001
    conformal_review_fpr: float = 0.01
    conformal_step_up_fpr: float = 0.05
    multi_action_cost: MultiActionCostModel | None = None


def _ci(metric, *arrays, opts: AuditOptions, seed_offset: int = 0, cluster=None) -> dict[str, float]:
    """Bootstrap interval; ``cluster`` (the day of each row) resamples whole days, because fraud arrives in bursts."""
    return bootstrap_ci(metric, *arrays, n_boot=opts.n_boot, seed=opts.seed + seed_offset, cluster=cluster)


def _daily_ci(q: pd.DataFrame, opts: AuditOptions) -> dict[str, float]:
    """Cluster bootstrap over days: whole days are resampled, so day-to-day luck is in the interval."""
    caught, fraud = q["caught"].to_numpy(), q["fraud"].to_numpy()
    est = float(caught.sum() / fraud.sum())
    rng = np.random.default_rng(opts.seed)
    vals = []
    for _ in range(opts.n_boot):
        i = rng.integers(0, len(q), len(q))
        if fraud[i].sum() > 0:
            vals.append(caught[i].sum() / fraud[i].sum())
    lo, hi = np.quantile(vals, [0.025, 0.975]) if vals else (float("nan"), float("nan"))
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "n_valid": len(vals)}


def _nan_to_none(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan_to_none(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def run_audit(tab: AuditTable, opts: AuditOptions | None = None, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run every audit section and return one JSON-friendly dict.

    Keys: ``summary``, ``headline``, ``split_gap``, ``windows``, ``daily_queue``, ``maturity`` (or ``None``),
    ``dollars`` (or ``None``), ``threshold`` (or ``None``), ``calibration`` (or ``None``), ``notes``,
    ``provenance`` (what produced this file: version, input hash, mapping, options, seed; supplied by the caller).

    ``split_gap`` compares two views of the SAME scores (a random sample of the period and the latest period). Nothing is
    retrained, so the difference is period-to-period drift, not split leakage.
    """
    o = opts or AuditOptions()
    t, y, s = tab.t, tab.y, tab.score
    n = len(y)
    t0 = float(t.min())
    days = max(1.0, (float(t.max()) - t0) / _DAY)
    # Volume and analyst capacity come from ALL rows of the file, labelled or not: the queue is sized for the events the
    # team actually faces, not for the (often tiny, selected) labelled subset that is graded.
    n_all = max(tab.all_rows, n)
    days_all = max(1.0, tab.all_days, days)
    per_day = o.queue_per_day or max(1, math.ceil(o.budget * n_all / days_all))
    selected = tab.unlabelled_mode == "drop" and tab.unlabelled > 0
    notes = list(tab.notes)
    day = np.floor((t - t0) / _DAY).astype(int)

    summary = {
        "rows": n, "fraud": int(y.sum()), "fraud_rate": float(y.mean()), "days": days,
        "start": pd.to_datetime(t0, unit="s", utc=True).strftime("%Y-%m-%d") if t0 > 1e8 else f"{t0:g}",
        "end": pd.to_datetime(float(t.max()), unit="s", utc=True).strftime("%Y-%m-%d") if t0 > 1e8 else f"{float(t.max()):g}",
        "queue_per_day": per_day, "budget": o.budget, "has_amount": tab.amount is not None,
        "has_label_time": tab.label_t is not None,
        "rows_in_file": n_all, "labelled_share": tab.labelled_share, "selected_sample": selected,
        "low_label_share": selected and tab.labelled_share < 0.2,
    }  # fmt: skip
    # With drop mode on a mostly unlabelled file the graded rows are the ones the old score chose to send for review.
    # The daily queue and the cost-optimal threshold are then answers about that selection, not about the book, so they
    # are flagged (and the threshold is not computed); rerunning with unlabelled="negative" grades every row.
    summary["not_meaningful"] = ["queue", "threshold"] if summary["low_label_share"] else []
    if summary["low_label_share"]:
        # The same condition also qualifies the headline rows that are still printed: they are computed on the labelled
        # rows only. The key exists only for such files, so every other result is unchanged.
        summary["labelled_only"] = ["dollar_recall", "pr_auc", "auc"]
        notes.append(
            f"Dollar recall, PR-AUC and ROC AUC are computed on the labelled {tab.labelled_share:.1%} of rows only, a selected sample, "
            "so read them as that sample's numbers, not the book's. Rerun with --unlabelled negative to grade every row."
        )
    if y.sum() < 30:
        notes.append(f"Only {int(y.sum())} fraud rows: every interval below is wide, and some are unreliable.")
    if days < 14:
        notes.append("The file covers under two weeks; the time-based views have very few windows.")

    # Headline numbers with bootstrap intervals.
    q = Q.daily_queue(t, y, s, per_day)
    headline = {
        "daily_queue_recall": _daily_ci(q, o),
        "recall_at_budget": _ci(lambda yy, ss: M.recall_at_budget(yy, ss, o.budget), y, s, opts=o, seed_offset=1, cluster=day),
        "pr_auc": _ci(M.pr_auc, y, s, opts=o, seed_offset=2, cluster=day),
        "auc": _ci(M.auc, y, s, opts=o, seed_offset=3, cluster=day),
        "pr_auc_baseline": float(y.mean()),
    }
    if tab.amount is not None:
        headline["dollar_recall"] = _ci(
            lambda yy, ss, aa: M.dollar_recall(yy, ss, aa, o.budget), y, s, tab.amount, opts=o, seed_offset=4, cluster=day
        )

    # Whole period (random sample) versus latest period (stability section): same scores, same budget, two ways to choose the test rows.
    perm = np.random.default_rng(o.seed).permutation(n)
    n_test = max(2, int(round(n * o.test_frac)))
    r_idx = np.sort(perm[:n_test])
    t_idx = np.arange(n - n_test, n)  # table is time-sorted
    rec = lambda yy, ss: M.recall_at_budget(yy, ss, o.budget)  # noqa: E731
    rnd = _ci(rec, y[r_idx], s[r_idx], opts=o, seed_offset=5, cluster=day[r_idx])
    lat = _ci(rec, y[t_idx], s[t_idx], opts=o, seed_offset=6, cluster=day[t_idx])
    gap = rnd["estimate"] - lat["estimate"] if math.isfinite(rnd["estimate"]) and math.isfinite(lat["estimate"]) else float("nan")
    split_gap = {
        "random": rnd, "latest": lat, "gap": gap, "test_frac": o.test_frac, "budget": o.budget,
        "latest_start_day": float((t[t_idx[0]] - t0) / _DAY),
    }  # fmt: skip

    # Recall by window over time.
    wk = np.floor((t - t0) / (o.window_days * _DAY)).astype(int)
    wrows = []
    for w in np.unique(wk):
        m = wk == w
        if y[m].sum() >= 1 and m.sum() >= 20:
            wrows.append({"window": int(w), "start_day": float(w * o.window_days), "events": int(m.sum()),
                          "fraud": int(y[m].sum()), "recall": M.recall_at_budget(y[m], s[m], o.budget)})  # fmt: skip
    if len(wrows) < 2:
        notes.append("Fewer than two usable time windows, so there is no recall-over-time trend.")

    # Label maturity.
    maturity = None
    if tab.label_t is not None:
        grid = [g for g in Q.DEFAULT_GRID_DAYS if g <= o.max_label_age_days]
        cur = Q.label_maturity_curve(t, tab.label_t, y, grid)
        mat = Q.recall_with_matured_labels(t, tab.label_t, y, s, o.budget, grid)
        maturity = {"curve": cur.to_dict("list"), "recall": mat.to_dict("list")}
        if (np.isfinite(tab.label_t[y]).sum()) == 0:
            notes.append("No fraud row has a label time: the maturity curve is empty.")
    else:
        notes.append("No label-time column: the label-maturity curve is omitted. Pass --label-time to include it.")

    # Dollars and cost-optimal threshold.
    dollars = threshold = None
    if tab.amount is not None:
        total = float(tab.amount[y].sum())
        alert = M.alert_mask(s, o.budget)
        dollars = {
            "fraud_dollars": total, "caught_dollars": float(tab.amount[alert & y].sum()),
            "count_recall": headline["recall_at_budget"]["estimate"],
            "dollar_recall": headline["dollar_recall"]["estimate"],
        }  # fmt: skip
        cap_day = o.capacity_per_day or per_day
        cap_total = int(cap_day * math.ceil(days_all))
        if summary["low_label_share"]:
            notes.append(
                f"Only {tab.labelled_share:.1%} of rows carry a label, so the daily-queue recall and the cost-optimal threshold are "
                "not meaningful (the graded rows are a selected sample) and the threshold is not computed. Rerun with --unlabelled negative."
            )
        else:
            ch = Q.cost_optimal_threshold(y, s, tab.amount, o.cost, loss_rate=o.loss_rate, max_alerts=cap_total)
            threshold = {
                "threshold": ch.threshold, "alerts": ch.alerts, "alert_share": ch.alert_share, "net_benefit": ch.net_benefit,
                "loss_prevented": ch.loss_prevented, "review_cost": ch.review_cost, "friction_cost": ch.friction_cost,
                "review_cost_usd": o.cost.review_cost_usd, "friction_cost_usd": o.cost.friction_cost_usd, "loss_rate": o.loss_rate,
                "curve": {"alerts": ch.curve["alerts"].tolist(), "net_benefit": ch.curve["net_benefit"].tolist(),
                          "threshold": ch.curve["threshold"].tolist()},
                "capacity_per_day": cap_day, "max_alerts": cap_total, "at_capacity": ch.at_capacity,
                "unconstrained": {"alerts": ch.unconstrained_alerts, "alert_share": ch.unconstrained_alerts / n,
                                  "net_benefit": ch.unconstrained_net_benefit},
            }  # fmt: skip
    else:
        notes.append("No amount column: dollar recall and the cost-optimal threshold are omitted. Pass --amount to include them.")

    # Calibration only when the score looks like a probability.
    calibration = None
    if s.min() >= 0 and s.max() <= 1:
        cal = M.calibration_table(y, s, 10)
        calibration = {
            "table": cal.to_dict("list"), "brier": M.brier_score(y, s), "ece": M.expected_calibration_error(y, s, 10),
            "brier_baseline": float(np.mean((y.mean() - y) ** 2)),
        }  # fmt: skip
    else:
        notes.append("The score is outside [0, 1], so it is not read as a probability and calibration is omitted.")

    # Score distribution drift (early period versus latest period).
    drift = None
    n_ref = n - n_test
    if n_ref >= 10 and n_test >= 10:
        psi = score_drift_psi(s[:n_ref], s[n_ref:])
        ks = score_drift_ks(s[:n_ref], s[n_ref:])
        drift = {
            "psi": psi["psi"],
            "status": psi["status"],
            "bins": psi["bins"],
            "ks_stat": ks["ks_stat"],
            "ks_p_value": ks["p_value"],
            "n_ref": psi["n_ref"],
            "n_cur": psi["n_cur"],
        }

    # Conformal triage (calibrated on early period, evaluated on latest) + four-action policy recommendation.
    conformal_policy = None
    if not summary["low_label_share"] and n_ref >= 50 and n_test >= 20 and (~y[:n_ref]).any():
        ctrl = ConformalRiskController(
            alpha_decline=o.conformal_decline_fpr,
            alpha_review=o.conformal_review_fpr,
            alpha_step_up=o.conformal_step_up_fpr,
        ).fit(s[:n_ref], y[:n_ref].astype(int))
        csum = ctrl.summary()
        triage_latest = ctrl.triage(s[n_ref:])
        y_lat = y[n_ref:]
        n_lat_neg = int((~y_lat).sum())
        n_lat_pos = int(y_lat.sum())
        counts_lat = {act: int(np.sum(triage_latest == act)) for act in ("decline", "review", "step_up", "approve")}
        dec_mask = triage_latest == "decline"
        rev_or_dec = dec_mask | (triage_latest == "review")
        any_act = rev_or_dec | (triage_latest == "step_up")
        conformal_policy = {
            "alpha_decline": o.conformal_decline_fpr,
            "alpha_review": o.conformal_review_fpr,
            "alpha_step_up": o.conformal_step_up_fpr,
            "n_cal_legit": csum.n_legit,
            "thresholds": {
                "decline": csum.decline_threshold,
                "review": csum.review_threshold,
                "step_up": csum.step_up_threshold,
            },
            "latest_counts": counts_lat,
            "latest_fpr": {
                "decline": float(np.sum(dec_mask & ~y_lat) / n_lat_neg) if n_lat_neg else None,
                "review_or_decline": float(np.sum(rev_or_dec & ~y_lat) / n_lat_neg) if n_lat_neg else None,
                "any_intervention": float(np.sum(any_act & ~y_lat) / n_lat_neg) if n_lat_neg else None,
            },
            "latest_recall": {
                "decline": float(np.sum(dec_mask & y_lat) / n_lat_pos) if n_lat_pos else None,
                "review_or_decline": float(np.sum(rev_or_dec & y_lat) / n_lat_pos) if n_lat_pos else None,
                "any_intervention": float(np.sum(any_act & y_lat) / n_lat_pos) if n_lat_pos else None,
            },
            "optimized": None,
        }
        if tab.amount is not None:
            cap_day = o.capacity_per_day or per_day
            cap_total = int(cap_day * math.ceil(days_all))
            mc = o.multi_action_cost or MultiActionCostModel.from_cost_model(o.cost, loss_rate=o.loss_rate)
            opt = optimize_policy_thresholds(
                y,
                s,
                tab.amount,
                mc,
                max_review_alerts=cap_total,
                max_decline_fpr=o.conformal_decline_fpr,
                max_step_up_rate=o.conformal_step_up_fpr,
                version="audit-v1",
            )
            conformal_policy["optimized"] = {
                "decline_threshold": opt.decline_threshold,
                "review_threshold": opt.review_threshold,
                "step_up_threshold": opt.step_up_threshold,
                "expected_net_benefit": opt.expected_net_benefit,
                "baseline_loss": opt.baseline_loss,
                "loss_prevented": opt.loss_prevented,
                "action_counts": opt.action_counts,
                "achieved_decline_fpr": opt.achieved_decline_fpr,
                "review_capacity_used": opt.review_capacity_used,
                "yaml": opt.to_yaml(),
            }

    # Segment diagnostics (user-supplied slice column, else amount quartiles when amount is present).
    slices_out = None
    sl_arr = tab.slices
    sl_col = tab.slice_name
    if sl_arr is None and tab.amount is not None and n >= 80:
        edges = np.quantile(tab.amount, [0.25, 0.50, 0.75])
        if edges[0] < edges[2]:
            q_idx = np.searchsorted(edges, tab.amount, side="right")
            q_labels = np.array(["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], dtype=object)
            sl_arr = q_labels[q_idx]
            sl_col = "amount_quartile"
    if sl_arr is not None:
        sm = slice_metrics(y, s, sl_arr, amount=tab.amount, budget=o.budget)
        if len(sm) > 0:
            slices_out = {
                "column": sl_col or "slice",
                "rows": sm.to_dict("records"),
                "disparity": slice_disparity(sm),
            }

    # Optional Champion vs Challenger paired comparison.
    comparison = None
    if tab.compare_score is not None:
        cmp = compare_scores_paired(
            y, s, tab.compare_score, amount=tab.amount, budget=o.budget, n_boot=o.n_boot, seed=o.seed + 7, cluster=day
        )
        cmp["challenger_column"] = tab.compare_name or "compare_score"
        comparison = cmp

    return _nan_to_none(
        {
            "summary": summary, "headline": headline, "split_gap": split_gap, "windows": wrows,
            "daily_queue": {
                "per_day": per_day, "days": len(q), "recall": headline["daily_queue_recall"],
                "alerts": int(q["alerts"].sum()), "caught": int(q["caught"].sum()),
                "not_meaningful": "queue" in summary["not_meaningful"],
            },
            "provenance": provenance or {},
            "labels": {"labelled_share": tab.labelled_share, "unlabelled": tab.unlabelled, "unlabelled_mode": tab.unlabelled_mode},
            "maturity": maturity, "dollars": dollars, "threshold": threshold, "calibration": calibration,
            "drift": drift, "conformal_policy": conformal_policy, "slices": slices_out, "comparison": comparison,
            "notes": notes,
        }
    )  # fmt: skip
