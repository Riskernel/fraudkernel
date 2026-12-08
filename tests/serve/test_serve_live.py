"""A real uvicorn server on an ephemeral port: streamed replay, chunked bodies, and the CLI commands."""

from __future__ import annotations

import json
import threading
import time

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")

from serve_helpers import KEY, ConstScorer, payload  # noqa: E402

from fraudkernel.cli import main  # noqa: E402
from fraudkernel.columns import FEATURE_COLUMNS, LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS  # noqa: E402
from fraudkernel.serve.app import MIN_KEY_LENGTH, create_app  # noqa: E402
from fraudkernel.serve.replay import ReplayError, replay, row_to_payload, wait_healthy  # noqa: E402


class Live:
    def __init__(self, app):
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started:
            assert time.monotonic() < deadline and self.thread.is_alive(), "server did not start"
            time.sleep(0.05)
        return f"http://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}"

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(15)


def test_payloads_never_carry_truth_or_the_label_process(payloads):
    allowed_top = {
        "event_id",
        "event_time",
        "account_id",
        "device_id",
        "ip_id",
        "counterparty_id",
        "counterparty_type",
        "event_type",
        "rail",
        "amount",
    }
    extras = {"category", "geo_km", "session_sec", "referrer_id", "legacy_score"}
    assert extras | allowed_top == set(FEATURE_COLUMNS) | {"event_id"}
    for p in payloads:
        assert set(p) == allowed_top | {"extra"} and set(p["extra"]) == extras
        assert not (set(p) | set(p["extra"])) & (set(TRUTH_COLUMNS) | set(LABEL_PROCESS_COLUMNS))
        json.dumps(p, allow_nan=False)


def test_row_to_payload_ignores_unobservable_columns_and_turns_nan_into_none(payloads):
    row = {**{c: payloads[0].get(c) for c in payloads[0] if c != "extra"}, **payloads[0]["extra"]}
    row.update({"is_fraud": 1, "observed_label": 1, "typology": "x", "referrer_id": float("nan")})
    out = row_to_payload(row)
    assert out["extra"]["referrer_id"] is None and "is_fraud" not in json.dumps(out) and "observed_label" not in json.dumps(out)


def test_replay_waits_out_a_429_without_real_sleeping():
    from fastapi.testclient import TestClient

    t = [0.0]
    client = TestClient(create_app(ConstScorer(), api_keys=[KEY], rate_limit_per_minute=2, clock=lambda: t[0]))

    def fake_sleep(s: float) -> None:
        t[0] += s

    s = replay(client, [payload(i) for i in range(1, 6)], api_key=KEY, sleep=fake_sleep, clock=lambda: t[0])
    assert s.sent == 5 and s.rate_limited_retries >= 1 and s.max_score == pytest.approx(0.9) and s.alerts is not None
    with pytest.raises(ReplayError, match="401"):
        replay(client, [payload(1)], api_key="wrong-key-0123456789", sleep=fake_sleep, clock=lambda: t[0])  # gitleaks:allow


def test_wait_healthy_gives_up():
    class Down:
        def get(self, path):
            raise ConnectionError

    t = [0.0]
    with pytest.raises(ReplayError):
        wait_healthy(Down(), 2.0, sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])


def test_real_server_replay_chunked_bodies_and_cli(fitted, payloads, make_scorer, capsys, monkeypatch):
    app = create_app(make_scorer(), api_keys=[KEY])
    with Live(app) as url, httpx.Client(base_url=url, timeout=30) as client:
        wait_healthy(client, 10)
        summary = replay(client, payloads[:25], api_key=KEY)
        assert summary.sent == 25 and summary.alerts is not None and summary.score_p99_us and summary.score_p99_us > 0

        def two_chunks(data: bytes):
            yield data[: len(data) // 2]
            yield data[len(data) // 2 :]

        ok = json.dumps(payload(10_001)).encode()
        assert (
            client.post(
                "/v1/score", content=two_chunks(ok), headers={**{"X-API-Key": KEY}, "content-type": "application/json"}
            ).status_code
            == 200
        )
        big = client.post("/v1/score", content=two_chunks(b"x" * 140_000), headers={"X-API-Key": KEY})
        assert big.status_code == 413  # a chunked body has no Content-Length; the cap is enforced while streaming

    with Live(
        create_app(make_scorer(), api_keys=[KEY])
    ) as url2:  # a fresh service: the same event ids with other content would be a 409
        monkeypatch.setenv("FRAUDKERNEL_API_KEY", KEY)
        assert main(["replay", "--url", url2, "--n-events", "1000", "--limit", "7", "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["sent"] == 7 and KEY not in json.dumps(out)


def test_cli_exit_codes(monkeypatch, capsys):
    monkeypatch.delenv("FRAUDKERNEL_API_KEY", raising=False)
    assert main(["serve"]) == 2 and main(["replay"]) == 2
    assert "FRAUDKERNEL_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("FRAUDKERNEL_API_KEY", "short")
    assert main(["serve"]) == 2
    monkeypatch.setenv("FRAUDKERNEL_API_KEY", KEY)
    assert main(["replay", "--n-events", "500"]) == 2
    assert main(["replay", "--url", "http://127.0.0.1:1", "--wait", "0.2", "--n-events", "1000"]) == 3
    assert KEY not in capsys.readouterr().err


def test_cli_serve_builds_an_authenticated_app(monkeypatch, tmp_path, capsys):
    from fastapi.testclient import TestClient

    import fraudkernel.serve as serve_pkg

    got: dict = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: got.update(app=app, **kw))
    monkeypatch.setattr(serve_pkg, "fit_demo_scorer", lambda *a, **k: ConstScorer())
    monkeypatch.setenv("FRAUDKERNEL_API_KEY", KEY)
    rc = main(["serve", "--host", "0.0.0.0", "--port", "9", "--db", str(tmp_path / "a.db"), "--log", str(tmp_path / "d.jsonl")])
    assert rc == 0 and got["host"] == "0.0.0.0" and got["port"] == 9
    c = TestClient(got["app"])
    assert c.get("/v1/stats").status_code == 401 and c.get("/v1/stats", headers={"X-API-Key": KEY}).status_code == 200
    assert KEY not in capsys.readouterr().out


def test_cli_key_floor_matches_the_app():
    from fraudkernel import _cli_serve

    assert _cli_serve.MIN_KEY_LENGTH == MIN_KEY_LENGTH
