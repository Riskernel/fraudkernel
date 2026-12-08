"""M3 review fixes: bad numbers are refused at the boundary, the compose demo fits the rate limit, and serving equals batch."""

from __future__ import annotations

import importlib
import inspect
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from serve_helpers import KEY, ConstScorer, batch_scores, make_event, payload

from fraudkernel import sim
from fraudkernel.features import FeatureSpec, batch_features
from fraudkernel.schema import Event
from fraudkernel.serve import DecisionService, DetectorScorer, create_app
from fraudkernel.serve.replay import ReplayError, replay, row_to_payload
from fraudkernel.serve.scoring import EventTimeError, IncrementalFeatureProvider

TestClient = pytest.importorskip("fastapi.testclient").TestClient

HDR = {"X-API-Key": KEY}


def _client(scorer, **kw):
    return TestClient(create_app(scorer, api_keys=[KEY], **kw))


def _post(c, body: str | dict):
    data = body if isinstance(body, str) else json.dumps(body)
    return c.post("/v1/score", content=data, headers={**HDR, "content-type": "application/json"})


def _raw(**kw) -> str:
    base = json.dumps(payload(1))
    d = json.loads(base)
    d.update(kw)
    return json.dumps(d)


# -- B1 --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutation",
    [
        ("amount", "1e999"),
        ("amount", "NaN"),
        ("amount", "-Infinity"),
        ("amount", "1e30"),
        ("event_time", '"0001-01-01T00:00:00"'),
        ("event_time", '"9999-12-31T23:59:59"'),
        ("account_id", str(2**70)),
        ("account_id", str(2**60)),
        ("event_id", str(2**63)),
    ],
)
def test_bad_numbers_are_refused_with_422(mutation):
    name, raw = mutation
    body = re.sub(rf'"{name}": [^,}}]+', f'"{name}": {raw}', _raw())
    r = _post(_client(ConstScorer()), body)
    assert r.status_code == 422, (name, r.status_code, r.text[:200])


def test_non_finite_extra_value_is_refused():
    r = _post(_client(ConstScorer()), _raw(extra={"geo_km": 1.0}).replace('"geo_km": 1.0', '"geo_km": 1e999'))
    assert r.status_code == 422


def test_schema_rejects_non_finite_numbers():
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            make_event(1, amount=bad)
        with pytest.raises(ValueError):
            make_event(1, extra={"x": bad})


def test_a_refused_event_changes_no_later_score(events, make_scorer):
    """The review's probe: one infinite amount used to shift every later score. Now it is refused and leaves no trace."""
    clean, dirty = _client(make_scorer()), _client(make_scorer())
    bad = [
        re.sub(r'"amount": [^,}]+', '"amount": 1e999', json.dumps(events[0].model_dump(mode="json"))),
        re.sub(r'"event_time": "[^"]+"', '"event_time": "9999-01-01T00:00:00"', json.dumps(events[1].model_dump(mode="json"))),
    ]
    for i, ev in enumerate(events[:30]):
        if i == 10:
            for b in bad:
                assert _post(dirty, b).status_code == 422
        a, b2 = _post(clean, ev.model_dump(mode="json")), _post(dirty, ev.model_dump(mode="json"))
        assert a.status_code == b2.status_code == 200
        assert a.json()["score"] == b2.json()["score"], f"event index {i}"


def test_alert_ids_beyond_64_bits_are_422_not_500():
    c = _client(ConstScorer())
    assert c.get(f"/v1/alerts/{2**70}", headers=HDR).status_code == 422
    assert c.post(f"/v1/alerts/{2**70}/label", json={"label": "fraud"}, headers=HDR).status_code == 422
    assert c.get(f"/v1/alerts?offset={2**70}", headers=HDR).status_code == 422


# -- B3: served features equal batch ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def long_world():
    """A world longer than the old 5000-event buffer, with missing ids injected in every id column."""
    df = sim.make("cnp_card_testing", seed=3, n_events=6000, view="observable")
    df = df.sort_values("event_time", kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(5)
    for c in ("device_id", "ip_id", "counterparty_id"):
        df.loc[rng.random(len(df)) < 0.2, c] = -1
    ref = df["account_id"].to_numpy() % 40
    df["referrer_id"] = np.where(rng.random(len(df)) < 0.6, np.nan, ref)
    return df


def test_served_features_equal_batch_past_any_buffer_with_missing_ids(long_world):
    df = long_world
    assert len(df) > 5000
    for c in ("device_id", "ip_id", "counterparty_id", "referrer_id"):
        assert ((df[c] < 0) | df[c].isna()).any(), f"{c} should have missing ids"
    # Event times arrive as datetimes with microsecond resolution; the simulator stores nanoseconds. Floor the frame to
    # microseconds so the batch table and the service see the same instants (a nanosecond remainder moves secs_since_prev
    # by about 5e-7).
    df = df.assign(event_time=df["event_time"].dt.floor("us"))
    spec = FeatureSpec.from_frame(df, use_labels=False)
    want = batch_features(df, spec)
    prov = IncrementalFeatureProvider(spec, wall_clock=lambda: 4e9)
    cols = [
        "event_id",
        *[
            c
            for c in df.columns
            if c in Event.model_fields or c in ("category", "geo_km", "session_sec", "referrer_id", "legacy_score")
        ],
    ]
    rows = []
    for rec in df[sorted(set(cols))].to_dict("records"):
        rows.append(prov.features_for(Event.model_validate(row_to_payload(rec))).iloc[0].to_numpy("float64"))
    got = np.vstack(rows)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want.to_numpy("float64"), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_scores_equal_batch_scores_on_a_prefix(fitted, events, make_scorer):
    sc = make_scorer()
    got = np.array([sc.score_event(e).score for e in events[:60]])
    want = batch_scores(fitted.detector, fitted.provider.spec, events[:60])  # type: ignore[attr-defined]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


# -- out-of-order and time policy ------------------------------------------------------------------------------------------


def _ev(i, t, account=1):
    return Event.model_validate(
        {"event_id": i, "event_time": t, "account_id": account, "event_type": "payment", "rail": "card_cnp", "amount": 5.0}
    )


def _prov():
    spec = FeatureSpec(entities=("account_id",), rails=("card_cnp",), use_labels=False, pair_features=False)
    return IncrementalFeatureProvider(spec, wall_clock=lambda: 4e9)


def test_late_event_is_processed_at_the_latest_time_sees_earlier_arrivals_and_is_counted():
    p = _prov()
    p.features_for(_ev(1, "2025-01-01T10:00:00"))
    X = p.features_for(_ev(2, "2025-01-01T09:00:00"))  # an hour late
    assert p.n_clamped == 1
    # a late event sees every event that arrived before it (ties at the clock included); see test_serve_clock.py for the rules
    assert X["account_id_n_prior"].iloc[0] == 1.0
    nxt = p.features_for(_ev(3, "2025-01-01T10:00:01"))
    assert nxt["account_id_n_prior"].iloc[0] == 2.0  # the late event is history now, at the latest time


def test_event_far_beyond_the_wall_clock_is_refused_and_leaves_the_clock_alone():
    now = datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp()
    spec = FeatureSpec(entities=("account_id",), rails=("card_cnp",), use_labels=False, pair_features=False)
    p = IncrementalFeatureProvider(spec, wall_clock=lambda: now, max_future_skew_s=3600.0)
    p.features_for(_ev(1, "2026-06-01T00:00:00"))
    with pytest.raises(EventTimeError):
        p.features_for(_ev(2, "2026-06-03T00:00:00"))
    p.features_for(_ev(3, "2026-06-01T00:00:05"))  # the clock was not poisoned
    assert p.engine.latest_time == datetime(2026, 6, 1, 0, 0, 5, tzinfo=timezone.utc).timestamp()


def test_http_future_event_is_422_and_late_event_is_200(make_scorer):
    c = _client(make_scorer())
    assert _post(c, payload(1, event_time="2025-02-01T00:00:00")).status_code == 200
    assert _post(c, payload(2, event_time="2025-01-01T00:00:00")).status_code == 200  # late: scored at the latest time
    assert _post(c, payload(3, event_time="2090-01-01T00:00:00")).status_code == 422
    assert _post(c, payload(4, event_time="2025-02-01T00:00:01")).status_code == 200


# -- retries ---------------------------------------------------------------------------------------------------------------


def test_a_retried_event_returns_the_first_score_and_enters_history_once(make_scorer):
    sc = make_scorer()
    c = _client(sc)
    first = _post(c, payload(1, event_time="2025-02-01T00:00:00"))
    again = _post(c, payload(1, event_time="2025-02-01T00:00:00"))
    assert first.status_code == again.status_code == 200 and first.json()["score"] == again.json()["score"]
    assert sc.provider.engine.n_events == 1  # type: ignore[attr-defined]


def test_a_reused_event_id_with_different_content_is_409(make_scorer):
    c = _client(make_scorer())
    assert _post(c, payload(1, amount=5.0)).status_code == 200
    assert _post(c, payload(1, amount=5000.0)).status_code == 409


# -- save and load ---------------------------------------------------------------------------------------------------------


def test_saved_scorer_records_the_feature_spec_and_refuses_the_old_format(tmp_path, make_scorer):
    sc = make_scorer()
    sc.save(tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "serve.json").read_text())
    assert meta["format"] == 2 and meta["spec"]["entities"] and "history_events" not in meta
    meta["format"] = 1
    (tmp_path / "m" / "serve.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="format"):
        DetectorScorer.load(tmp_path / "m")


def test_load_fails_closed_when_the_detector_wants_a_column_the_engine_cannot_build(tmp_path, make_scorer):
    sc = make_scorer()
    sc.save(tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "serve.json").read_text())
    meta["columns"] = [*meta["columns"], "account_id_known_fraud"]
    (tmp_path / "m" / "serve.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="cannot compute"):
        DetectorScorer.load(tmp_path / "m")


def test_decision_service_counts_duplicates():
    svc = DecisionService(ConstScorer(score=0.1))
    e = make_event(1)
    svc.score(e)
    svc.score(e)
    assert svc.stats()["duplicates"] == 1 and svc.stats()["scored"] == 1


# -- N7, N14, B2 -----------------------------------------------------------------------------------------------------------


def test_openapi_and_docs_pages_are_not_served():
    c = _client(ConstScorer())
    for path in ("/v1/openapi.json", "/openapi.json", "/docs", "/redoc"):
        assert c.get(path).status_code == 404, path
        assert c.get(path, headers=HDR).status_code == 404, path


def test_label_route_does_its_database_work_off_the_event_loop():
    import asyncio

    svc = DecisionService(ConstScorer(score=0.9))
    c = TestClient(create_app(ConstScorer(score=0.9), api_keys=[KEY], service=svc))
    assert _post(c, payload(1)).status_code == 200
    seen: list[bool] = []
    real = svc.store.label

    def spy(alert_id: int, label: str):
        try:
            asyncio.get_running_loop()
            seen.append(True)  # called on the event loop thread
        except RuntimeError:
            seen.append(False)
        return real(alert_id, label)

    svc.store.label = spy  # type: ignore[method-assign]
    r = c.post("/v1/alerts/1/label", json={"label": "fraud"}, headers=HDR)
    assert r.status_code == 200 and seen == [False]


def test_label_body_nested_far_beyond_the_parser_limit_is_422():
    c = _client(ConstScorer())
    deep = "[" * 30_000 + "]" * 30_000
    r = c.post("/v1/alerts/1/label", content=deep, headers={**HDR, "content-type": "application/json"})
    assert r.status_code == 422


def test_screen_and_api_have_separate_buckets():
    c = _client(ConstScorer(), rate_limit_per_minute=5)
    for _ in range(5):
        assert c.get("/v1/stats", headers=HDR).status_code == 200
    assert c.get("/v1/stats", headers=HDR).status_code == 429
    assert c.get("/ui/stats", headers=HDR).status_code == 200  # the screen is not starved by API traffic
    for _ in range(4):
        assert c.get("/ui/stats", headers=HDR).status_code == 200
    assert c.get("/ui/stats", headers=HDR).status_code == 429
    assert c.get("/healthz").status_code == 200


# -- the compose demo, docs and image --------------------------------------------------------------------------------------

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[2]


def _compose() -> dict:
    return yaml.safe_load((ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8"))


def _compose_rate() -> float:
    cmd = _compose()["services"]["replay"]["command"]
    return float(cmd[cmd.index("--rate") + 1])


def _docs_curl_body() -> dict:
    text = (ROOT / "docs" / "serve.md").read_text(encoding="utf-8")
    m = re.search(r"-d '(\{[^']*\})'", text)
    assert m, "docs/serve.md should show the score request"
    return json.loads(m.group(1))


def test_compose_replay_rate_is_well_under_the_default_limit():
    limit = (
        inspect.signature(importlib.import_module("fraudkernel.serve.app").create_app).parameters["rate_limit_per_minute"].default
    )
    assert _compose_rate() * 60 <= 0.6 * limit, "the replay must leave room for the screen and the person's own requests"


def test_documented_request_succeeds_while_the_compose_replay_runs():
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    def sleep(s: float) -> None:
        clock["t"] += s

    c = _client(ConstScorer(score=0.1), clock=now)
    statuses: list[int] = []

    def stream():
        for i in range(500):
            if i == 450:  # by now the old setup had used its whole minute of quota
                statuses.append(_post(c, _docs_curl_body()).status_code)
                statuses.append(c.get("/v1/stats", headers=HDR).status_code)
                statuses.append(c.get("/ui/stats", headers=HDR).status_code)
            yield payload(1000 + i, event_time="2025-01-01T10:00:00")

    summary = replay(c, stream(), api_key=KEY, rate_per_second=_compose_rate(), sleep=sleep, clock=now)
    assert statuses == [200, 200, 200], statuses
    assert summary.sent == 500 and summary.rate_limited_retries == 0


def test_demo_curl_is_inside_the_replay_world_and_uses_a_free_event_id():
    body = _docs_curl_body()
    assert body["event_time"].startswith("2025-01-01") and body["event_id"] >= 900_000_000  # replay worlds start 2025-01-01
    Event.model_validate(body)


def test_compose_limits_memory_and_processes_and_the_image_is_pinned_and_carries_the_notice():
    svc = _compose()["services"]
    for name in ("api", "replay"):
        assert svc[name].get("mem_limit") and svc[name].get("pids_limit"), name
    docker = (ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^FROM python:\S+@sha256:[0-9a-f]{64}\b", docker, re.M)
    assert re.search(r"^COPY .*\bNOTICE\b", docker, re.M)


def test_replay_names_an_event_id_conflict_clearly():
    c = _client(ConstScorer(score=0.1))
    assert _post(c, payload(5, amount=5.0)).status_code == 200
    with pytest.raises(ReplayError, match="different content"):
        replay(c, iter([payload(5, amount=6.0)]), api_key=KEY)


def test_docs_say_what_they_do_and_carry_no_latency_figure():
    text = (ROOT / "docs" / "serve.md").read_text(encoding="utf-8")
    assert "simple and correct" not in text
    for word in ("late", "incremental", "in memory", "duplicate"):
        assert word in text, word
    assert not re.search(r"\d\s*(ms|milliseconds?|microseconds?|µs)\b", text), (
        "no latency number before the live step re-measures it"
    )


def test_stats_screen_names_what_the_latency_covers():
    c = _client(ConstScorer())
    assert "Scoring latency including lock wait" in c.get("/ui/stats", headers=HDR).text
