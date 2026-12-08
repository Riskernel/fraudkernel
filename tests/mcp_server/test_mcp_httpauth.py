"""The bearer-token guard in front of the streamable HTTP app."""

from __future__ import annotations

import hmac

import pytest
from starlette.testclient import TestClient

from fraudkernel.mcp import InMemoryServe, LocalOps, build_server, httpauth

TOKEN = "s3cret-token-0123456789"
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _app(tmp_path, token):
    server = build_server(InMemoryServe(), LocalOps(tmp_path / "r", tmp_path / "e"))
    return httpauth.build_http_app(server, "0.0.0.0", token)  # noqa: S104


def test_requests_without_the_right_token_get_401(tmp_path):
    with TestClient(_app(tmp_path, TOKEN)) as c:
        for h in (
            {},
            {"Authorization": "Bearer nope"},
            {"Authorization": TOKEN},
            {"Authorization": f"Basic {TOKEN}"},
            {"x-api-key": TOKEN},
        ):
            r = c.post("/mcp", json=INIT, headers={**HEADERS, **h})
            assert r.status_code == 401, h
            assert TOKEN not in r.text
            assert r.headers.get("www-authenticate", "").lower().startswith("bearer")


def test_the_right_token_reaches_the_mcp_app(tmp_path):
    with TestClient(_app(tmp_path, TOKEN)) as c:
        r = c.post("/mcp", json=INIT, headers={**HEADERS, "Authorization": f"Bearer {TOKEN}"})
        assert r.status_code == 200, r.text
        assert "serverInfo" in r.text


def test_without_a_configured_token_the_app_is_unwrapped(tmp_path):
    with TestClient(_app(tmp_path, None)) as c:
        assert c.post("/mcp", json=INIT, headers=HEADERS).status_code == 200


def test_the_comparison_is_constant_time(monkeypatch):
    calls: list[tuple] = []
    real = hmac.compare_digest
    monkeypatch.setattr(httpauth.hmac, "compare_digest", lambda a, b: calls.append((a, b)) or real(a, b))
    assert httpauth.token_matches("Bearer " + TOKEN, TOKEN) is True
    assert httpauth.token_matches("Bearer wrong", TOKEN) is False
    assert httpauth.token_matches(None, TOKEN) is False
    assert httpauth.token_matches("Bearer " + TOKEN + "x", TOKEN) is False
    assert calls and all(isinstance(a, bytes) and isinstance(b, bytes) for a, b in calls)


@pytest.mark.parametrize(
    ("host", "ok"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("0.0.0.0", False),
        ("127.0.0.5", False),
        ("", False),
        ("::", False),
    ],  # noqa: S104
)
def test_is_loopback_matches_what_the_sdk_protects(host, ok):
    assert httpauth.is_loopback(host) is ok
