"""Every MCP tool is listed and called through the SDK's in-memory client, against the in-process demo backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from fraudkernel.mcp import TOOL_NAMES, InMemoryServe, LocalOps, build_server
from fraudkernel.schema import RAIL_NAMES

REPO = Path(__file__).resolve().parents[2]
EVENT = {
    "event_id": 7,
    "event_time": "2026-03-01T12:00:00Z",
    "account_id": 42,
    "event_type": "payment",
    "rail": "card",
    "amount": 4000.0,
}


def _rail() -> str:
    return "card" if "card" in RAIL_NAMES else RAIL_NAMES[0]


@pytest.fixture
def event() -> dict[str, Any]:
    return {**EVENT, "rail": _rail()}


@pytest.fixture
def server(tmp_path: Path):
    ops = LocalOps(results_dir=tmp_path / "results", experiments_dir=REPO / "experiments")
    return build_server(InMemoryServe(), ops)


def run(server, fn):
    """Open an in-memory client on the server and run `fn(client)`."""

    async def go():
        async with Client(server) as c:
            return await fn(c)

    return anyio.run(go)


def data(res) -> dict[str, Any]:
    assert not res.is_error, res.content
    assert res.structured_content is not None
    return res.structured_content


def test_all_ten_tools_are_listed_with_schemas(server):
    tools = run(server, lambda c: c.list_tools()).tools
    assert sorted(t.name for t in tools) == sorted(TOOL_NAMES)
    assert len(TOOL_NAMES) == 10
    for t in tools:
        assert t.description, t.name
        assert t.input_schema.get("type") == "object"
    by = {t.name: t for t in tools}
    assert by["score_event"].input_schema["required"] == ["event"]
    assert by["label_alert"].input_schema["properties"]["label"]["enum"] == ["fraud", "legit"]
    assert by["list_alerts"].annotations.read_only_hint is True
    assert by["label_alert"].annotations.read_only_hint is False


def test_alert_workflow_score_list_get_label(server, event):
    async def flow(c: Client):
        scored = data(await c.call_tool("score_event", {"event": event}))
        assert 0.0 < scored["score"] <= 1.0
        assert scored["reasons"] and {"code", "feature", "contribution"} <= set(scored["reasons"][0])
        aid = scored["alert_id"]
        assert aid, "a 4000 payment queues an alert in the demo backend"
        small = data(await c.call_tool("score_event", {"event": {**event, "event_id": 8, "amount": 1.0, "device_id": 3}}))
        assert small["alert_id"] is None and small["score"] < scored["score"]

        listed = data(await c.call_tool("list_alerts", {}))
        assert listed["count"] == 1 and listed["alerts"][0]["alert_id"] == aid
        got = data(await c.call_tool("get_alert", {"alert_id": aid}))
        assert got["reasons"] == scored["reasons"] and got["evidence"][0]["event_id"] == 7
        done = data(await c.call_tool("label_alert", {"alert_id": aid, "label": "fraud", "note": "confirmed"}))
        assert done["status"] == "labeled" and done["label"] == "fraud"
        assert data(await c.call_tool("list_alerts", {"status": "open"}))["count"] == 0
        assert data(await c.call_tool("list_alerts", {"status": "labeled"}))["count"] == 1

    run(server, flow)


@pytest.mark.parametrize(
    ("tool", "args", "needle"),
    [
        ("score_event", {"event": {"event_id": 1}}, "not a valid event"),
        ("score_event", {"event": {}, "detector": "nope"}, ""),
        ("get_alert", {"alert_id": "A-999999"}, "404"),
        ("label_alert", {"alert_id": "A-1", "label": "maybe"}, ""),
        ("describe_schema", {"name": "NoSuchContract"}, "unknown contract"),
        ("run_benchmark", {"config": "no_such_config"}, "no experiment config"),
        ("run_benchmark", {"config": "../../etc/passwd"}, "no experiment config"),
        ("get_leaderboard", {"metric": "score_p99_us"}, "not ranked"),
    ],
)
def test_bad_calls_come_back_as_tool_errors(server, tool, args, needle):
    res = run(server, lambda c: c.call_tool(tool, args))
    assert res.is_error
    assert needle in "".join(getattr(b, "text", "") for b in res.content)


def test_list_detectors_and_describe_schema(server):
    dets = data(run(server, lambda c: c.call_tool("list_detectors", {})))
    names = {d["name"] for d in dets["detectors"]}
    assert {"hand_rules", "gradient_boosting"} <= names and dets["count"] == len(dets["detectors"])
    allnames = data(run(server, lambda c: c.call_tool("describe_schema", {})))
    assert {"Event", "Score", "ExperimentConfig"} <= set(allnames["names"])
    ev = data(run(server, lambda c: c.call_tool("describe_schema", {"name": "Event"})))
    assert ev["json_schema"]["properties"]["amount"]


def test_run_benchmark_then_leaderboard(server, tmp_path):
    async def flow(c: Client):
        empty = data(await c.call_tool("get_leaderboard", {}))
        assert empty["entries"] == [] and empty["count"] == 0
        ran = data(
            await c.call_tool(
                "run_benchmark", {"config": "smoke", "scenarios": ["cnp_card_testing"], "seeds": [0], "n_events": 3000}
            )
        )
        assert ran["config_name"] == "smoke" and ran["detector"] == "gradient_boosting" and ran["full_spec"] is False
        assert Path(ran["out"]).is_file() and Path(ran["out"]).parent == tmp_path / "results"
        assert "pr_auc" in ran["summary"]["cnp_card_testing"]
        (tmp_path / "results" / "notes.json").write_text("{}", encoding="utf-8")
        board = data(await c.call_tool("get_leaderboard", {"metric": "pr_auc"}))
        assert board["count"] == 1 and board["skipped"] == ["notes.json"]
        row = board["entries"][0]
        assert row["rank"] == 1 and row["detector"] == "gradient_boosting" and 0.0 <= row["value"] <= 1.0
        assert data(await c.call_tool("get_leaderboard", {"full_spec_only": True}))["count"] == 0
        assert data(await c.call_tool("get_leaderboard", {"benchmark": "fk-bench-v1"}))["count"] == 0

    run(server, flow)
