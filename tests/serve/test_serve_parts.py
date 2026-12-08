"""The alert store, the decision log and the limits, with no web framework."""

from __future__ import annotations

import json
import threading

import pytest
from serve_helpers import make_event

from fraudkernel.schema import ReasonCode, Score
from fraudkernel.serve import AlertStore, DecisionLog, LatencyWindow, RateLimiter


def _score(i: int, s: float = 0.9) -> Score:
    return Score(event_id=i, score=s, model_version="m", reasons=[ReasonCode(code="R", feature="amount", contribution=0.2)])


def test_second_alert_for_the_same_event_returns_the_first_id():
    st = AlertStore()
    a, b = st.add(_score(1), make_event(1)), st.add(_score(1), make_event(1))
    assert a == b and st.counts()["open"] == 1


def test_concurrent_adds_all_land():
    st = AlertStore()

    def work(base: int) -> None:
        for k in range(20):
            st.add(_score(base + k), make_event(base + k))

    threads = [threading.Thread(target=work, args=(100 * t,)) for t in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert st.counts()["open"] == 160 and len({a["id"] for a in st.list(None, 500)}) == 160


def test_labels_move_alerts_between_statuses_and_bad_input_is_refused():
    st = AlertStore()
    ids = [st.add(_score(i, s), make_event(i)) for i, s in [(1, 0.2), (2, 0.8), (3, 0.5)]]
    assert [a["event_id"] for a in st.list("open")] == [2, 3, 1]  # highest score first
    assert st.label(ids[1], "fraud")["status"] == "fraud"  # type: ignore[index]
    assert st.counts() == {"open": 2, "fraud": 1, "legit": 0}
    assert [a["event_id"] for a in st.list("fraud")] == [2]
    assert st.label(999, "legit") is None
    with pytest.raises(ValueError):
        st.label(ids[0], "maybe")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        st.list("nonsense")


def test_alerts_survive_reopening_a_file_store(tmp_path):
    p = tmp_path / "alerts.db"
    st = AlertStore(p)
    st.add(_score(7), make_event(7))
    st.close()
    again = AlertStore(p)
    assert [a["event_id"] for a in again.list()] == [7] and again.list()[0]["reasons"][0]["code"] == "R"


def test_decision_log_lines_are_plain_json_with_no_hash_or_chain_fields(tmp_path):
    log = DecisionLog(tmp_path / "sub" / "d.jsonl")
    for i in (1, 2, 3):
        log.write(make_event(i), _score(i), flagged=i == 2, threshold=0.5, alert_id=i if i == 2 else None)
    lines = (tmp_path / "sub" / "d.jsonl").read_text().splitlines()
    recs = [json.loads(line) for line in lines]
    assert len(recs) == 3 and [r["decision"] for r in recs] == ["pass", "flag", "pass"]
    banned = ("hash", "chain", "prev", "sig", "seal", "digest", "nonce", "merkle")
    for r in recs:
        assert not [k for k in r if any(b in k.lower() for b in banned)], r.keys()
        assert r["reason_codes"] == ["R"] and r["event_id"] in (1, 2, 3)


def test_decision_log_without_a_path_does_nothing():
    DecisionLog(None).write(make_event(1), _score(1), flagged=False, threshold=0.5, alert_id=None)


def test_rate_limiter_with_a_fake_clock():
    t = [0.0]
    rl = RateLimiter(2, 10.0, lambda: t[0])
    assert rl.check("a") == (True, 0.0) and rl.check("a")[0]
    t[0] = 3.0
    ok, wait = rl.check("a")
    assert not ok and wait == pytest.approx(7.0)
    assert rl.check("b")[0]  # another key has its own budget
    t[0] = 10.5
    assert rl.check("a")[0]
    with pytest.raises(ValueError):
        RateLimiter(0)


def test_latency_window_percentiles_and_bound():
    w = LatencyWindow(size=100)
    assert w.summary() == {"n": 0, "p50_us": None, "p99_us": None}
    for v in range(1, 201):
        w.add(float(v))
    s = w.summary()
    assert s["n"] == 100 and s["p50_us"] == pytest.approx(150.5) and s["p99_us"] > 195  # type: ignore[operator]
