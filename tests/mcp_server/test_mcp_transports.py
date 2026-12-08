"""The HTTP adapter against a real local HTTP server, the MCP server on top of it, and the stdio transport."""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import anyio
import pytest
from mcp import Client, StdioServerParameters

import fraudkernel
from fraudkernel.mcp import TOOL_NAMES, HttpServeClient, InMemoryServe, LocalOps, ServeClient, ServeError, build_server

from .test_mcp_tools import EVENT, _rail


@pytest.fixture
def api():
    """A scoring API stand-in: the four documented endpoints over an InMemoryServe, on a free local port."""
    backend = InMemoryServe()

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, doc: Any) -> None:
            raw = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict[str, Any]:
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

        def _run(self, fn):
            try:
                self._send(200, fn())
            except ServeError as exc:
                self._send(exc.status, {"detail": exc.message})

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/v1/alerts":
                st = q.get("status")

                def listing() -> Any:
                    rows = backend.list_alerts(status="all", limit=int(q.get("limit", 50)))["alerts"]
                    if st == "open":
                        return [r for r in rows if r["status"] == "open"]
                    if st in ("fraud", "legit"):
                        return [r for r in rows if r["label"] == st]
                    return rows

                try:
                    self._send(200, listing())
                except ServeError as exc:
                    self._send(exc.status, {"detail": exc.message})
            elif u.path.startswith("/v1/alerts/"):
                self._run(lambda: backend.get_alert(u.path.rsplit("/", 1)[1]))
            else:
                self._send(404, {"detail": "no such route"})

        def do_POST(self):  # noqa: N802
            body = self._body()
            if self.path == "/v1/score":
                det = body.pop("detector", None)
                self._run(lambda: backend.score_event(body, detector=det))
            elif self.path.startswith("/v1/alerts/") and self.path.endswith("/label"):
                aid = self.path.split("/")[3]
                self._run(lambda: backend.label_alert(aid, body.get("label", ""), body.get("note", "")))
            else:
                self._send(404, {"detail": "no such route"})

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_http_client_round_trip_and_errors(api):
    c = HttpServeClient(api)
    assert isinstance(c, ServeClient) and isinstance(InMemoryServe(), ServeClient)
    ev = {**EVENT, "rail": _rail()}
    scored = c.score_event(ev)
    assert scored["alert_id"]
    assert c.list_alerts(status="open", limit=5)["count"] == 1
    assert c.list_alerts(min_score=0.999)["count"] == 0
    assert c.list_alerts(status="labeled")["count"] == 0
    with pytest.raises(ServeError) as edet:
        c.score_event(ev, detector="other")
    assert edet.value.status == 422
    assert c.get_alert(scored["alert_id"])["event_id"] == 7
    assert c.label_alert(scored["alert_id"], "legit", "checked")["label"] == "legit"
    assert c.list_alerts(status="labeled")["count"] == 1 and c.list_alerts(status="open")["count"] == 0
    assert c.list_alerts(status="all")["count"] == 1
    with pytest.raises(ServeError) as e404:
        c.get_alert("404")
    assert e404.value.status == 404 and "no alert" in e404.value.message
    with pytest.raises(ServeError) as e422:
        c.score_event({"event_id": 1})
    assert e422.value.status == 422


def test_http_client_unreachable_and_bad_url():
    with pytest.raises(ServeError) as e:
        HttpServeClient("http://127.0.0.1:9", timeout=2).list_alerts()
    assert e.value.status == 0 and "cannot reach" in e.value.message
    with pytest.raises(ValueError, match="http"):
        HttpServeClient("ftp://example.invalid")


def test_mcp_tools_over_the_http_adapter(api, tmp_path):
    server = build_server(HttpServeClient(api), LocalOps(tmp_path / "r", tmp_path / "e"))

    async def flow():
        async with Client(server) as c:
            ok = await c.call_tool("score_event", {"event": {**EVENT, "rail": _rail()}})
            assert not ok.is_error and ok.structured_content["alert_id"]
            miss = await c.call_tool("get_alert", {"alert_id": "404"})
            assert miss.is_error and "404" in miss.content[0].text

    anyio.run(flow)
    down = build_server(HttpServeClient("http://127.0.0.1:9", timeout=2), LocalOps(tmp_path / "r", tmp_path / "e"))

    async def flow_down():
        async with Client(down) as c:
            res = await c.call_tool("list_alerts", {})
            assert res.is_error and "cannot reach" in res.content[0].text

    anyio.run(flow_down)


def test_stdio_transport_lists_and_calls_every_tool(tmp_path):
    src = str(Path(fraudkernel.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "fraudkernel.mcp", "--demo", "--results-dir", str(tmp_path / "r"), "--experiments-dir", str(tmp_path / "e")],
        env=env,
    )

    async def flow():
        async with Client(params) as c:
            names = sorted(t.name for t in (await c.list_tools()).tools)
            assert names == sorted(TOOL_NAMES)
            calls = {
                "score_event": {"event": {**EVENT, "rail": _rail()}},
                "score_agent_proposal": {
                    "proposal": {
                        "proposal_id": "stdio_prop_1",
                        "timestamp": "2026-03-01T12:00:00Z",
                        "tool_name": "create_payout",
                        "account_id": "acct_1",
                        "amount": 500.0,
                    }
                },
                "list_alerts": {},
                "get_alert": {"alert_id": "1"},
                "label_alert": {"alert_id": "1", "label": "fraud"},
                "run_benchmark": {"config": "missing"},
                "stress_test_detector": {
                    "detector": "hand_rules",
                    "scenario": "cnp_card_testing",
                    "n_events": 2000,
                    "attacks": ["smurfing_split"],
                },
                "get_leaderboard": {},
                "list_detectors": {},
                "describe_schema": {"name": "Score"},
            }
            assert set(calls) == set(TOOL_NAMES)
            out = {}
            for name in TOOL_NAMES:  # in plan order: scoring first so the alert exists for get_alert and label_alert
                out[name] = await c.call_tool(name, calls[name])
            assert [n for n, r in out.items() if r.is_error] == ["run_benchmark"]  # no such config in the empty folder
            assert out["label_alert"].structured_content["label"] == "fraud"

    anyio.run(flow)
