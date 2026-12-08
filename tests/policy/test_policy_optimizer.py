"""Tests for MultiActionCostModel and optimize_policy_thresholds."""

from __future__ import annotations

import numpy as np
import pytest

from fraudkernel.eval import cost_optimal_threshold
from fraudkernel.policy import MultiActionCostModel, load_policy, optimize_policy_thresholds
from fraudkernel.sim import CostModel


def test_optimize_policy_thresholds_hand_example_and_yaml_roundtrip(tmp_path):
    # Construct 4 clear risk strata:
    # 1) Very high scores: 100% high-value fraud -> decline
    # 2) Upper-mid scores: ~60% fraud, high value -> review
    # 3) Mid scores: ~15% fraud, moderate value -> step_up (cheap challenge beats expensive review)
    # 4) Low scores: 0% fraud -> approve
    y = np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.linspace(0.99, 0.01, len(y))
    amt = np.array([500.0] * 3 + [300.0] * 4 + [150.0] * 4 + [50.0] * 9)

    cost = MultiActionCostModel(
        review_cost_usd=10.0,
        friction_cost_usd=5.0,
        decline_friction_usd=40.0,
        step_up_cost_usd=0.25,
        step_up_abandon_usd=2.0,
        step_up_catch_rate=0.65,
        review_catch_rate=0.90,
        decline_catch_rate=1.0,
        chargeback_fee_usd=15.0,
    )
    opt = optimize_policy_thresholds(
        y,
        s,
        amt,
        cost,
        max_review_alerts=3,
        max_decline_fpr=0.05,
        max_step_up_rate=0.30,
        version="opt-test-1",
        use_conformal_decline=False,
    )
    assert opt.expected_net_benefit > 0.0
    assert opt.action_counts["review"] <= 3
    assert opt.achieved_decline_fpr <= 0.05 + 1e-12
    assert sum(opt.action_counts.values()) == len(y)

    # Emitted YAML loads cleanly through strict load_policy().
    p = tmp_path / "policy.yaml"
    p.write_text(opt.to_yaml(), encoding="utf-8")
    loaded = load_policy(p)
    assert loaded.version == "opt-test-1"
    assert loaded.default_action == "approve"
    # Strictly descending thresholds.
    scores = [r.min_score for r in loaded.decisions]
    assert scores == sorted(scores, reverse=True) and len(scores) == len(set(scores))


def test_optimize_policy_respects_conformal_decline_and_beats_or_matches_binary():
    rng = np.random.default_rng(10)
    n = 3_000
    y = (rng.random(n) < 0.03).astype(int)
    s = np.clip(0.02 + 0.7 * y * rng.random(n) + 0.12 * rng.random(n), 0.0, 1.0)
    amt = rng.uniform(50.0, 800.0, n)

    cm = CostModel(review_cost_usd=5.0, friction_cost_usd=3.0)
    binary = cost_optimal_threshold(y, s, amt, cm, max_alerts=60)
    mc = MultiActionCostModel(
        review_cost_usd=5.0,
        friction_cost_usd=3.0,
        decline_friction_usd=15.0,
        step_up_cost_usd=0.2,
        step_up_abandon_usd=1.5,
        step_up_catch_rate=0.6,
        review_catch_rate=1.0,
        decline_catch_rate=1.0,
        chargeback_fee_usd=0.0,
    )
    opt = optimize_policy_thresholds(
        y, s, amt, mc, max_review_alerts=60, max_decline_fpr=0.002, max_step_up_rate=0.05, use_conformal_decline=True
    )
    assert opt.expected_net_benefit >= binary.net_benefit - 1e-6
    assert opt.action_counts["review"] <= 60
    assert opt.achieved_decline_fpr <= 0.002 + 1e-12
    assert opt.action_counts["step_up"] <= int(0.05 * n)

    # Also accepts CostModel directly.
    opt_cm = optimize_policy_thresholds(y, s, amt, cm, max_review_alerts=60, max_decline_fpr=0.002)
    assert opt_cm.expected_net_benefit >= 0.0


def test_optimize_policy_handles_ties_and_unprofitable_scores():
    # Unprofitable: huge costs, tiny amounts -> all approve.
    cost = MultiActionCostModel(
        review_cost_usd=100.0,
        friction_cost_usd=50.0,
        decline_friction_usd=500.0,
        step_up_cost_usd=50.0,
        step_up_abandon_usd=50.0,
        chargeback_fee_usd=0.0,
    )
    opt = optimize_policy_thresholds([1, 0, 0, 0], [0.9, 0.4, 0.2, 0.1], [5.0, 5.0, 5.0, 5.0], cost)
    assert opt.bundle.decisions == []
    assert opt.expected_net_benefit == 0.0
    assert opt.action_counts == {"decline": 0, "review": 0, "step_up": 0, "approve": 4}

    # Tied scores are never split across bands.
    tied = optimize_policy_thresholds(
        [1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5], [1000.0, 10.0, 10.0, 10.0], MultiActionCostModel(), use_conformal_decline=False
    )
    assert all(v in (0, 4) for v in tied.action_counts.values())


def test_optimize_policy_validation_errors():
    with pytest.raises(ValueError, match=">= 0"):
        MultiActionCostModel(review_cost_usd=-1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        MultiActionCostModel(step_up_catch_rate=1.5)
    with pytest.raises(ValueError, match="non-empty"):
        optimize_policy_thresholds([], [], [])
    with pytest.raises(ValueError, match="finite"):
        optimize_policy_thresholds([0, 1], [0.1, float("nan")], [10.0, 20.0])
    with pytest.raises(ValueError, match="only 0 and 1"):
        optimize_policy_thresholds([0, 2], [0.1, 0.9], [10.0, 20.0])
    with pytest.raises(ValueError, match="max_decline_fpr"):
        optimize_policy_thresholds([0, 1], [0.1, 0.9], [10.0, 20.0], max_decline_fpr=1.5)
    with pytest.raises(ValueError, match="max_step_up_rate"):
        optimize_policy_thresholds([0, 1], [0.1, 0.9], [10.0, 20.0], max_step_up_rate=-0.1)
    with pytest.raises(ValueError, match="max_review_alerts"):
        optimize_policy_thresholds([0, 1], [0.1, 0.9], [10.0, 20.0], max_review_alerts=-1)


def test_optimizer_conformal_decline_handles_high_max_decline_fpr():
    """P1-FK1 regression: max_decline_fpr > 0.99 must not crash ConformalRiskController."""
    rng = np.random.default_rng(17)
    n = 400
    y = (rng.random(n) < 0.08).astype(int)
    s = np.where(y == 1, rng.normal(2.5, 0.5, n), rng.normal(0.0, 0.8, n))
    amt = rng.uniform(50.0, 500.0, n)
    res = optimize_policy_thresholds(y, s, amt, max_decline_fpr=0.995, use_conformal_decline=True)
    assert res.achieved_decline_fpr <= 0.995 + 1e-9
    assert res.bundle.version == "v1-optimized"
