"""Exact multi-action policy threshold optimiser emitting validated :class:`PolicyBundle` configs.

Production fraud teams route events across four actions (``decline``, ``review``, ``step_up``, ``approve``) with
distinct catch rates, review capacities, and customer-friction costs. :func:`optimize_policy_thresholds` solves the
joint expected net-benefit problem across all four bands in ``O(n log n)`` time via prefix sums and sliding-window
maxima, respects both analyst review capacity and an auto-decline FPR cap (optionally reinforced by finite-sample
conformal control), and returns a strictly validated :class:`~fraudkernel.policy.PolicyBundle`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import yaml
from numpy.typing import ArrayLike

from ..eval.conformal import ConformalRiskController
from ..sim.costs import CostModel
from .bundle import DecisionRule, PolicyBundle, ReasonRuleSpec

__all__ = [
    "MultiActionCostModel",
    "OptimizedPolicy",
    "optimize_policy_thresholds",
]


@dataclass(frozen=True)
class MultiActionCostModel:
    """Per-action economics for ``decline``, ``review``, ``step_up`` and ``approve`` (illustrative defaults)."""

    review_cost_usd: float = 5.0
    friction_cost_usd: float = 3.0
    decline_friction_usd: float = 15.0
    step_up_cost_usd: float = 0.25
    step_up_abandon_usd: float = 2.0
    step_up_catch_rate: float = 0.65
    review_catch_rate: float = 0.90
    decline_catch_rate: float = 1.00
    chargeback_fee_usd: float = 15.0
    loss_rate: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "review_cost_usd",
            "friction_cost_usd",
            "decline_friction_usd",
            "step_up_cost_usd",
            "step_up_abandon_usd",
            "chargeback_fee_usd",
        ):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        for name in ("step_up_catch_rate", "review_catch_rate", "decline_catch_rate", "loss_rate"):
            v = getattr(self, name)
            if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    @classmethod
    def from_cost_model(cls, cost: CostModel, *, loss_rate: float = 1.0) -> MultiActionCostModel:
        """Build a multi-action cost model anchored to a binary :class:`~fraudkernel.sim.costs.CostModel`."""
        return cls(
            review_cost_usd=cost.review_cost_usd,
            friction_cost_usd=cost.friction_cost_usd,
            decline_friction_usd=max(cost.friction_cost_usd * 3.0, cost.review_cost_usd),
            loss_rate=loss_rate,
        )


@dataclass(frozen=True)
class OptimizedPolicy:
    """Jointly optimal four-action thresholds plus expected dollar economics and validated :class:`PolicyBundle`."""

    bundle: PolicyBundle
    decline_threshold: float | None
    review_threshold: float | None
    step_up_threshold: float | None
    expected_net_benefit: float
    baseline_loss: float
    loss_prevented: float
    action_counts: dict[str, int]
    achieved_decline_fpr: float
    review_capacity_used: float

    def to_yaml(self) -> str:
        """Render ``self.bundle`` as plain YAML loadable by :func:`fraudkernel.policy.load_policy`."""
        payload = self.bundle.model_dump(mode="json")
        return yaml.safe_dump(payload, sort_keys=False)


def _sliding_window_argmax(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """For every ``i in 0..m-1``, return ``max_{j in [i, min(m-1, i + window)]} values[j]`` and its argmax ``j``.

    Runs in ``O(m)`` via a monotonic decreasing deque, breaking ties toward smaller indices (fewer interventions).
    """
    m = int(values.size)
    best_val = np.full(m, -math.inf, dtype="float64")
    best_idx = np.arange(m, dtype="int64")
    dq: deque[int] = deque()
    for i in range(m - 1, -1, -1):
        limit = i + window
        while dq and dq[0] > limit:
            dq.popleft()
        vi = float(values[i])
        if math.isfinite(vi):
            # Strict '>' keeps smaller index on equal benefit (fewer alerts / less friction).
            while dq and float(values[dq[-1]]) <= vi:
                dq.pop()
            dq.append(i)
        if dq:
            best_idx[i] = dq[0]
            best_val[i] = float(values[dq[0]])
    return best_val, best_idx


def optimize_policy_thresholds(
    y: ArrayLike,
    score: ArrayLike,
    amount: ArrayLike,
    cost: MultiActionCostModel | CostModel | None = None,
    *,
    max_review_alerts: int | None = None,
    max_decline_fpr: float = 0.001,
    max_step_up_rate: float = 0.05,
    version: str = "v1-optimized",
    reason_codes: Sequence[ReasonRuleSpec] = (),
    rule_params: dict[str, int | float] | None = None,
    use_conformal_decline: bool = True,
) -> OptimizedPolicy:
    """Find jointly optimal ``decline``, ``review``, and ``step_up`` thresholds maximising expected net dollars.

    Events sorted by descending ``score`` are partitioned into four contiguous bands ``[0, d)`` (``decline``),
    ``[d, r)`` (``review``), ``[r, s)`` (``step_up``), and ``[s, n)`` (``approve``), cutting only between strictly
    distinct scores so ties are never split. ``d`` is capped so legitimate false declines stay at or below
    ``max_decline_fpr`` (and below the finite-sample conformal quantile when ``use_conformal_decline=True``);
    ``r - d`` stays within ``max_review_alerts``; and ``s - r`` stays within ``max_step_up_rate * n``.
    """
    if isinstance(cost, CostModel):
        cm = MultiActionCostModel.from_cost_model(cost)
    else:
        cm = cost or MultiActionCostModel()

    yb = np.asarray(y, dtype="float64")
    s = np.asarray(score, dtype="float64")
    amt = np.asarray(amount, dtype="float64")
    if yb.size == 0 or not (yb.shape == s.shape == amt.shape) or yb.ndim != 1:
        raise ValueError("y, score and amount must be non-empty 1D arrays of equal length")
    if not (np.isfinite(s).all() and np.isfinite(amt).all() and np.isfinite(yb).all()):
        raise ValueError("y, score and amount must contain only finite values")
    if not set(np.unique(yb)).issubset({0.0, 1.0}):
        raise ValueError("y must contain only 0 and 1 values")
    if not 0.0 <= max_decline_fpr <= 1.0:
        raise ValueError("max_decline_fpr must be in [0, 1]")
    if not 0.0 <= max_step_up_rate <= 1.0:
        raise ValueError("max_step_up_rate must be in [0, 1]")
    if max_review_alerts is not None and max_review_alerts < 0:
        raise ValueError("max_review_alerts must be >= 0")

    n = int(yb.size)
    pos_bool = yb == 1.0
    n_neg = int((~pos_bool).sum())
    order = np.argsort(-s, kind="stable")
    so = s[order]
    yo = pos_bool[order]
    ao = np.maximum(amt[order], 0.0)

    # Full exposure per fraud event if left unblocked: direct loss + dispute fee.
    exposure = np.where(yo, ao * cm.loss_rate + cm.chargeback_fee_usd, 0.0)
    is_legit = (~yo).astype("float64")

    # Per-row net benefit over approving (approve = 0 baseline gain).
    row_dec = exposure * cm.decline_catch_rate - is_legit * cm.decline_friction_usd
    row_rev = exposure * cm.review_catch_rate - cm.review_cost_usd - is_legit * cm.friction_cost_usd
    row_su = exposure * cm.step_up_catch_rate - cm.step_up_cost_usd - is_legit * cm.step_up_abandon_usd

    g_dec = np.concatenate([[0.0], np.cumsum(row_dec)])
    g_rev = np.concatenate([[0.0], np.cumsum(row_rev)])
    g_su = np.concatenate([[0.0], np.cumsum(row_su)])
    cum_neg = np.concatenate([[0], np.cumsum((~yo).astype("int64"))])
    cum_exp = np.concatenate([[0.0], np.cumsum(exposure)])

    # Valid cutpoints k in 0..n: never cut inside a block of tied scores.
    valid = np.empty(n + 1, dtype=bool)
    valid[0] = True
    valid[n] = True
    if n > 1:
        valid[1:n] = so[:-1] > so[1:]

    # Determine upper bound d_max for auto-decline from max_decline_fpr and optional conformal guarantee.
    if max_decline_fpr == 0.0 or n_neg == 0:
        d_max = 0
    else:
        max_fp_decl = math.floor(max_decline_fpr * n_neg)
        d_max = int(np.searchsorted(cum_neg, max_fp_decl, side="right")) - 1
        d_max = max(0, min(d_max, n))
        if use_conformal_decline and max_decline_fpr < 1.0:
            ctrl = ConformalRiskController(
                alpha_decline=max_decline_fpr,
                alpha_review=max_decline_fpr,
                alpha_step_up=max_decline_fpr,
            ).fit(s, pos_bool.astype(int))
            c_thr = ctrl.summary().decline_threshold
            if math.isinf(c_thr):
                d_max = 0
            else:
                # Strict conformal cutoff: scores strictly above c_thr satisfy p_legit <= max_decline_fpr.
                c_count = int(np.sum(so > c_thr))
                d_max = min(d_max, c_count)

    cap_rev = n if max_review_alerts is None else min(n, int(max_review_alerts))
    cap_su = min(n, math.floor(max_step_up_rate * n))

    # Exact decomposition: NB(d, r, s) = (g_dec[d] - g_rev[d]) + (g_rev[r] - g_su[r]) + g_su[s].
    c_arr = np.where(valid, g_su, -math.inf)
    best_c, best_s_for_r = _sliding_window_argmax(c_arr, cap_su)

    b_arr = np.where(valid, (g_rev - g_su) + best_c, -math.inf)
    best_v, best_r_for_d = _sliding_window_argmax(b_arr, cap_rev)

    a_arr = np.where(valid, (g_dec - g_rev) + best_v, -math.inf)
    eligible = a_arr[: d_max + 1]
    d_star = int(np.argmax(eligible))
    r_star = int(best_r_for_d[d_star])
    s_star = int(best_s_for_r[r_star])
    net_best = float(a_arr[d_star])

    if not math.isfinite(net_best) or net_best <= 0.0:
        d_star = r_star = s_star = 0
        net_best = 0.0

    # Strictly descending thresholds for non-empty bands (guaranteed by valid[k] tie discipline).
    rules: list[DecisionRule] = []
    t_dec: float | None = None
    t_rev: float | None = None
    t_su: float | None = None
    if d_star > 0:
        t_dec = float(so[d_star - 1])
        rules.append(DecisionRule(min_score=t_dec, action="decline"))
    if r_star > d_star:
        t_rev = float(so[r_star - 1])
        rules.append(DecisionRule(min_score=t_rev, action="review"))
    if s_star > r_star:
        t_su = float(so[s_star - 1])
        rules.append(DecisionRule(min_score=t_su, action="step_up"))

    bundle = PolicyBundle(
        version=version,
        decisions=rules,
        default_action="approve",
        rule_params=dict(rule_params or {}),
        reason_codes=list(reason_codes),
    )

    loss_prevented = float(
        cum_exp[d_star] * cm.decline_catch_rate
        + (cum_exp[r_star] - cum_exp[d_star]) * cm.review_catch_rate
        + (cum_exp[s_star] - cum_exp[r_star]) * cm.step_up_catch_rate
    )
    n_dec = d_star
    n_rev = r_star - d_star
    n_su = s_star - r_star
    n_app = n - s_star
    achieved_fpr = float(cum_neg[d_star] / n_neg) if n_neg > 0 else 0.0
    cap_used = float(n_rev / cap_rev) if cap_rev > 0 else 0.0

    return OptimizedPolicy(
        bundle=bundle,
        decline_threshold=t_dec,
        review_threshold=t_rev,
        step_up_threshold=t_su,
        expected_net_benefit=net_best,
        baseline_loss=float(cum_exp[n]),
        loss_prevented=loss_prevented,
        action_counts={"decline": n_dec, "review": n_rev, "step_up": n_su, "approve": n_app},
        achieved_decline_fpr=achieved_fpr,
        review_capacity_used=cap_used,
    )
