"""Tests for the ai_agent_abuse episode scenario and frozen SCENARIOS preservation."""

from __future__ import annotations

import numpy as np
import pandas as pd

import fraudkernel
from fraudkernel.sim import core


def test_ai_agent_abuse_registered_only_in_episode_scenarios():
    # Frozen 6 benchmark scenarios must stay unchanged.
    assert len(fraudkernel.list_scenarios()) == 6
    assert "ai_agent_abuse" not in fraudkernel.list_scenarios()
    assert "ai_agent_abuse" in core.EPISODE_SCENARIOS
    assert "ai_agent_abuse" in fraudkernel.list_scenarios(episodes=True)


def test_ai_agent_abuse_schema_determinism_and_patterns():
    df1 = fraudkernel.make("ai_agent_abuse", seed=0, n_events=15_000)
    df2 = fraudkernel.make("ai_agent_abuse", seed=0, n_events=15_000)
    df3 = fraudkernel.make("ai_agent_abuse", seed=1, n_events=15_000)

    pd.testing.assert_frame_equal(df1, df2)
    assert not df1["amount"].equals(df3["amount"])
    assert len(df1) == 15_000
    assert df1["event_time"].is_monotonic_increasing
    assert (df1["amount"] >= 0).all()

    typs = set(df1["typology"].astype(str).unique())
    assert {"legit", "agent_refund_smurf", "agent_payout_hijack"} <= typs

    # Smurfing bursts target amounts below typical $50 automated approval caps (overlap blending adjusts a minority).
    smurf = df1[df1["typology"] == "agent_refund_smurf"]
    assert len(smurf) > 50
    assert (smurf["event_type"] == "refund").all()
    assert smurf["amount"].median() <= 50.0 and (smurf["amount"] <= 50.0).mean() > 0.55
    assert (smurf["loss_usd"] > 0).mean() > 0.90

    # Hijack cases begin with payout_change (hop=0) followed by higher-value payouts (hop>0).
    hijack = df1[df1["typology"] == "agent_payout_hijack"]
    assert len(hijack) > 30
    assert (hijack[hijack["hop"] == 0]["event_type"] == "payout_change").all()
    assert hijack[hijack["hop"] == 0]["loss_usd"].median() == 0.0
    assert hijack[hijack["hop"] > 0]["loss_usd"].median() > 100.0
    assert (hijack[hijack["hop"] > 0]["loss_usd"] > 0).mean() > 0.90

    # Labels never arrive before the event.
    arrived = df1[df1["label_time"].notna()]
    assert len(arrived) > 0 and (arrived["label_time"] > arrived["event_time"]).all()


def test_ai_agent_abuse_edge_cases():
    zero = fraudkernel.make("ai_agent_abuse", seed=0, n_events=2_000, fraud_rate=0.0)
    assert len(zero) == 2_000 and zero["is_fraud"].sum() == 0 and np.isfinite(zero["amount"]).all()
    small = fraudkernel.make("ai_agent_abuse", seed=2, n_events=1_000)
    assert len(small) == 1_000 and small["is_fraud"].sum() > 0
