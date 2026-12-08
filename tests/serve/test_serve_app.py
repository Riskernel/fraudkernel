"""The HTTP app: auth, size cap, rate limit, validation, alerts, the htmx screen and the headers."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("jinja2")

from fastapi.testclient import TestClient  # noqa: E402
from serve_helpers import KEY, ConstScorer, batch_scores, payload  # noqa: E402

from fraudkernel.schema import ReasonCode  # noqa: E402
from fraudkernel.serve import AlertStore, DecisionLog, DecisionService  # noqa: E402
from fraudkernel.serve.app import MIN_KEY_LENGTH, create_app  # noqa: E402

H = {"X-API-Key": KEY}


@pytest.fixture
def build(tmp_path):
    def _build(scorer=None, *, threshold=0.0, **kw):
        scorer = scorer or ConstScorer()
        svc = DecisionService(
            scorer, store=AlertStore(), decision_log=DecisionLog(tmp_path / "d.jsonl"), alert_threshold=threshold
        )
        return TestClient(create_app(scorer, api_keys=[KEY], service=svc, **kw)), svc

    return _build


def test_app_refuses_to_start_without_a_key_or_with_a_short_one():
    with pytest.raises(ValueError, match="no API key"):
        create_app(ConstScorer(), api_keys=[])
    with pytest.raises(ValueError, match=str(MIN_KEY_LENGTH)):
        create_app(ConstScorer(), api_keys=["short"])
    create_app(ConstScorer(), api_keys=[], require_auth=False)  # a throwaway local experiment is allowed


@pytest.mark.parametrize(
    "method,path",
    [("post", "/v1/score"), ("get", "/v1/stats"), ("get", "/v1/alerts"), ("get", "/v1/alerts/1"), ("post", "/v1/alerts/1/label")],
)
def test_api_requires_a_key(build, method, path):
    c, _ = build()
    r = getattr(c, method)(path)
    assert r.status_code == 401 and "Bearer" in r.headers["www-authenticate"]
    assert getattr(c, method)(path, headers={"X-API-Key": "wrong-key-0123456789"}).status_code == 401  # gitleaks:allow
    assert getattr(c, method)(path, headers={"Authorization": "Bearer wrong-key-0123456789"}).status_code == 401


def test_header_and_bearer_both_work_and_healthz_is_open(build):
    c, _ = build()
    assert c.get("/healthz").json() == {"status": "ok"}
    assert c.post("/v1/score", json=payload(1), headers=H).status_code == 200
    assert c.post("/v1/score", json=payload(2), headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert c.post("/v1/score", json=payload(3), headers={"Authorization": f"bearer {KEY}"}).status_code == 200


def test_body_over_the_cap_is_413_by_content_length(build):
    c, svc = build(max_body_bytes=500)
    assert c.post("/v1/score", content=b"x" * 600, headers=H).status_code == 413
    assert c.post("/v1/score", json=payload(1), headers=H).status_code == 200
    assert svc.stats()["scored"] == 1


def test_bad_bodies_are_422_and_never_500(build):
    c, _ = build()
    assert c.post("/v1/score", content=b"not json", headers=H).status_code == 422
    assert c.post("/v1/score", json={"event_id": 1}, headers=H).status_code == 422
    assert c.post("/v1/score", json={**payload(1), "surprise": 1}, headers=H).status_code == 422
    assert c.post("/v1/score", json={**payload(1), "amount": -5}, headers=H).status_code == 422


def test_rate_limit_is_429_with_retry_after_and_recovers(build):
    t = [0.0]
    c, _ = build(rate_limit_per_minute=3, clock=lambda: t[0])
    assert [c.post("/v1/score", json=payload(i), headers=H).status_code for i in (1, 2, 3)] == [200, 200, 200]
    r = c.post("/v1/score", json=payload(4), headers=H)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    t[0] = 61.0
    assert c.post("/v1/score", json=payload(5), headers=H).status_code == 200


def test_a_scoring_failure_is_a_plain_500_without_the_cause(build):
    class Boom(ConstScorer):
        def score_event(self, event):
            raise RuntimeError("secret internal detail")

    c, _ = build(Boom())
    r = c.post("/v1/score", json=payload(1), headers=H)
    assert r.status_code == 500 and "secret internal detail" not in r.text


def test_scores_over_the_threshold_make_alerts_and_others_do_not(build):
    c, svc = build(ConstScorer(0.9), threshold=0.5)
    c.post("/v1/score", json=payload(1), headers=H)
    c2, svc2 = build(ConstScorer(0.1), threshold=0.5)
    c2.post("/v1/score", json=payload(1), headers=H)
    assert svc.store.counts()["open"] == 1 and svc2.store.counts()["open"] == 0


def test_alert_api_list_get_label(build):
    c, _ = build()
    for i in (1, 2, 3):
        c.post("/v1/score", json=payload(i), headers=H)
    rows = c.get("/v1/alerts", headers=H).json()
    assert len(rows) == 3
    aid = rows[0]["id"]
    assert c.get(f"/v1/alerts/{aid}", headers=H).json()["event"]["event_id"] == rows[0]["event_id"]
    assert c.post(f"/v1/alerts/{aid}/label", json={"label": "fraud"}, headers=H).json()["status"] == "fraud"
    assert len(c.get("/v1/alerts?status=fraud", headers=H).json()) == 1
    assert c.post(f"/v1/alerts/{aid}/label", json={"label": "maybe"}, headers=H).status_code == 422
    assert c.get("/v1/alerts/999", headers=H).status_code == 404
    assert c.get("/v1/alerts?status=bogus", headers=H).status_code == 422


def test_stats_report_counts_and_p99(build):
    c, _ = build()
    for i in range(12):
        c.post("/v1/score", json=payload(i + 1), headers=H)
    s = c.get("/v1/stats", headers=H).json()
    assert s["scored"] == 12 and s["score_latency"]["n"] == 12 and s["score_latency"]["p99_us"] > 0
    assert s["total_latency"]["p99_us"] >= s["score_latency"]["p50_us"] and s["alerts"]["open"] == 12


def test_the_decision_log_gets_one_plain_line_per_event_and_never_the_key(build, tmp_path):
    c, _ = build()
    for i in (1, 2, 3):
        c.post("/v1/score", json=payload(i), headers=H)
    c.post("/v1/score", json=payload(9), headers={"X-API-Key": "wrong-key-0123456789"})  # gitleaks:allow
    text = (tmp_path / "d.jsonl").read_text()
    recs = [json.loads(line) for line in text.splitlines()]
    assert len(recs) == 3 and KEY not in text and "wrong-key" not in text
    assert not [k for r in recs for k in r if any(b in k for b in ("hash", "chain", "prev", "sig"))]


def _login(c: TestClient) -> None:
    r = c.post("/login", data={"key": KEY}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"


def test_screen_redirects_to_login_and_the_cookie_is_locked_down(build):
    c, _ = build()
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    bad = c.post("/login", data={"key": "wrong-key-0123456789"}, follow_redirects=False)  # gitleaks:allow
    assert bad.status_code == 401 and "set-cookie" not in bad.headers
    good = c.post("/login", data={"key": KEY}, follow_redirects=False)
    cookie = good.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and KEY.lower() not in cookie
    page = c.get("/")
    assert page.status_code == 200 and "/static/htmx.min.js" in page.text and 'hx-get="/ui/alerts"' in page.text


def test_screen_lists_alerts_and_shows_detail_with_reasons(build):
    reasons = [ReasonCode(code="VELOCITY", feature="amount", contribution=0.3, description="many in a row")]
    c, _ = build(ConstScorer(0.9, reasons=reasons))
    c.post("/v1/score", json=payload(1), headers=H)
    _login(c)
    table = c.get("/ui/alerts?status=open").text
    assert "<table>" in table and "#1" in table and "VELOCITY" in table
    assert "VELOCITY" in c.get("/ui/alerts/1").text and "many in a row" in c.get("/ui/alerts/1").text
    assert "No alerts" in c.get("/ui/alerts?status=fraud").text
    assert "scored" in c.get("/ui/stats").text.lower() or "events" in c.get("/ui/stats").text.lower()
    assert c.get("/ui/alerts?status=bogus").status_code == 422 and c.get("/ui/alerts/99").status_code == 404


def test_screen_routes_need_the_cookie(build):
    c, _ = build()
    assert c.get("/ui/alerts").status_code == 401 and c.get("/ui/stats").status_code == 401
    assert c.post("/ui/alerts/1/label?label=fraud", headers={"hx-request": "true"}).status_code == 401


def test_markup_in_event_fields_and_reasons_is_escaped(build):
    evil = ReasonCode(code="<b>x</b>", feature="f", contribution=0.1, description="<i>why</i>")
    c, _ = build(ConstScorer(0.9, reasons=[evil]))
    body = payload(1, event_type="<script>alert(1)</script>", extra={"category": "<img src=x onerror=alert(1)>"})
    assert c.post("/v1/score", json=body, headers=H).status_code == 200
    _login(c)
    for html in (c.get("/ui/alerts/1").text, c.get("/ui/alerts").text):
        assert "<script>alert(1)" not in html and "<img src=x" not in html and "<b>x</b>" not in html and "<i>why</i>" not in html
    detail = c.get("/ui/alerts/1").text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in detail and "&lt;b&gt;x&lt;/b&gt;" in detail


def test_ui_label_post_needs_the_htmx_header(build):
    c, svc = build()
    c.post("/v1/score", json=payload(1), headers=H)
    _login(c)
    assert c.post("/ui/alerts/1/label?label=fraud&status=open").status_code == 403
    assert svc.store.get(1)["status"] == "open"  # type: ignore[index]
    r = c.post("/ui/alerts/1/label?label=fraud&status=open", headers={"hx-request": "true"})
    assert r.status_code == 200 and svc.store.get(1)["status"] == "fraud"  # type: ignore[index]
    assert c.post("/ui/alerts/1/label?label=bogus", headers={"hx-request": "true"}).status_code == 422


def test_security_headers_and_static_files(build):
    c, _ = build()
    r = c.get("/login")
    assert (
        "default-src 'none'" in r.headers["content-security-policy"]
        and "frame-ancestors 'none'" in r.headers["content-security-policy"]
    )
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"
    assert c.get("/static/htmx.min.js").status_code == 200 and "unsafe-inline" not in r.headers["content-security-policy"]
    assert c.get("/static/LICENSE").status_code == 200


def test_sessions_expire_and_login_attempts_are_limited(build):
    t = [0.0]
    c, _ = build(clock=lambda: t[0], login_limit_per_minute=3)
    _login(c)
    assert c.get("/", follow_redirects=False).status_code == 200
    t[0] = 9 * 3600.0
    assert c.get("/", follow_redirects=False).status_code == 303
    bad_key = "wrong-key-0123456789"  # gitleaks:allow
    codes = [c.post("/login", data={"key": bad_key}, follow_redirects=False).status_code for _ in range(4)]
    assert 429 in codes


def test_http_score_equals_batch_score_for_a_streamed_world(fitted, events, make_scorer):
    sc = make_scorer()
    svc = DecisionService(sc, store=AlertStore(), alert_threshold=2.0)
    c = TestClient(create_app(sc, api_keys=[KEY], service=svc))
    want = batch_scores(fitted.detector, sc.provider.spec, events[:15])  # type: ignore[attr-defined]
    for i, ev in enumerate(events[:15]):
        r = c.post("/v1/score", json=json.loads(ev.model_dump_json()), headers=H)
        assert r.status_code == 200
        assert r.json()["score"] == pytest.approx(want[i], abs=1e-9) and np.isfinite(r.json()["score"])


def test_score_route_returns_reason_codes_for_the_demo_scorer(build, make_scorer, payloads):
    c, _ = build(make_scorer())
    bodies = [c.post("/v1/score", json=p, headers=H).json() for p in payloads[:25]]
    assert all("score" in b for b in bodies)
    assert any(b["reasons"] for b in bodies), "POST /v1/score must return non-empty reasons for a LightGBM demo scorer"
