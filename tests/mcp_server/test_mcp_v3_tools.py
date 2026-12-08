"""Tests for v0.3.0 MCP tools: `score_agent_proposal` and `stress_test_detector`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from fraudkernel.mcp import InMemoryServe, LocalOps, build_server

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def server(tmp_path: Path):
    ops = LocalOps(results_dir=tmp_path / "results", experiments_dir=REPO / "experiments")
    return build_server(InMemoryServe(), ops)


def _run(server, fn):
    async def _go():
        async with Client(server) as client:
            return await fn(client)

    return anyio.run(_go)


def _data(res) -> dict[str, Any]:
    assert not res.is_error, res.content
    assert res.structured_content is not None
    return res.structured_content


def test_mcp_score_agent_proposal_and_validation(server):
    proposal = {
        "proposal_id": "mcp_prop_1",
        "timestamp": "2026-03-01T12:00:00Z",
        "tool_name": "create_payout",
        "account_id": "acct_10",
        "agent_id": "agent_1",
        "session_id": "sess_1",
        "payee_id": "payee_9",
        "amount": 4000.0,
        "currency": "USD",
    }
    telemetry = {"account_ato_risk": 0.90, "payee_sanctioned": True}

    res = _data(_run(server, lambda c: c.call_tool("score_agent_proposal", {"proposal": proposal, "telemetry": telemetry})))
    assert 0.0 < res["score"] <= 1.0
    assert res["risk_score"] == f"{res['score']:.4f}"
    assert res["provider"] == "fraudkernel"
    assert "HIGH_ACCOUNT_ATO_RISK" in res["signals"]
    assert "SANCTIONED_PAYEE_SIGNAL" in res["signals"]
    assert res["reason_codes"] and res["alert_id"] is not None

    bad = _run(server, lambda c: c.call_tool("score_agent_proposal", {"proposal": {"proposal_id": "only_id"}}))
    assert bad.is_error


def test_mcp_stress_test_detector_and_guardrails(server):
    res = _data(
        _run(
            server,
            lambda c: c.call_tool(
                "stress_test_detector",
                {
                    "detector": "hand_rules",
                    "scenario": "cnp_card_testing",
                    "seed": 0,
                    "n_events": 2000,
                    "budget": 0.05,
                    "attacks": ["smurfing_split"],
                },
            ),
        )
    )
    assert res["detector"] == "hand_rules"
    assert res["scenario"] == "cnp_card_testing"
    assert len(res["rows"]) == 1 and res["rows"][0]["attack"] == "smurfing_split"

    for bad_args in (
        {"detector": "hand_rules", "n_events": 999_999},
        {"detector": "hand_rules", "n_events": 500},
        {"detector": "hand_rules", "budget": 0.0},
        {"detector": "hand_rules", "seed": -1},
        {"detector": "hand_rules", "attacks": []},
        {"detector": "hand_rules", "attacks": ["not_an_attack"]},
        {"detector": "no_such_detector", "n_events": 2000},
    ):
        err = _run(server, lambda c, a=bad_args: c.call_tool("stress_test_detector", a))
        assert err.is_error, bad_args
