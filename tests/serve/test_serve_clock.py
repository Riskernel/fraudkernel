"""R1 of the M3 re-review: one future-dated event must not freeze every entity's counters, and ties follow one rule.

Rules under test (see docs/serve.md, "Time handling"):

* An event ahead of the server clock by more than `max_future_skew_s` (default 300 s) is refused with 422 and changes nothing.
* Batch ties: events with exactly equal times do not see one another (a feature counts events strictly earlier). In-order
  equal-time events in the service follow the same rule.
* A late event is processed at the engine clock and sees EVERY event that arrived before it, ties at the clock included.
* At most `_MAX_PENDING` events wait at one instant.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from serve_helpers import KEY, payload

from fraudkernel.features import FeatureSpec, incremental
from fraudkernel.schema import Event, Score
from fraudkernel.serve import DecisionService, create_app
from fraudkernel.serve.scoring import EventTimeError, IncrementalFeatureProvider
from fraudkernel.serve.store import AlertStore

TestClient = pytest.importorskip("fastapi.testclient").TestClient

NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp()
SPEC = FeatureSpec(entities=("account_id",), rails=("card_cnp",), use_labels=False, pair_features=False)


def _iso(offset_s: float) -> str:
    return (datetime.fromtimestamp(NOW, tz=timezone.utc) + timedelta(seconds=offset_s)).isoformat()


def _ev(i: int, offset_s: float, account: int = 1) -> Event:
    return Event.model_validate(
        {
            "event_id": i,
            "event_time": _iso(offset_s),
            "account_id": account,
            "event_type": "payment",
            "rail": "card_cnp",
            "amount": 5.0,
        }
    )


def _prov(**kw) -> IncrementalFeatureProvider:
    return IncrementalFeatureProvider(SPEC, wall_clock=lambda: NOW, **kw)


def _burst(p: IncrementalFeatureProvider, n: int = 20) -> float:
    """`n` events on one account, one second apart and dated at the server clock; the last row's one-hour count."""
    row = None
    for i in range(n):
        row = p.features_for(_ev(100 + i, i))
    assert row is not None
    return float(row["account_id_cnt_1h"].iloc[0])


def test_card_testing_burst_still_counts_after_a_future_dated_event():
    p = _prov()
    p.features_for(_ev(1, 240, account=99))  # four minutes ahead: inside the default skew, so accepted and the clock moves
    assert _burst(p) == 19.0  # the burst saw every earlier burst event, although all of them were clamped
    assert p.n_clamped == 20


def test_an_event_a_day_ahead_is_refused_and_the_burst_counts_as_if_it_never_came():
    p = _prov()
    with pytest.raises(EventTimeError, match="ahead of the server clock"):
        p.features_for(_ev(1, 20 * 3600, account=99))
    assert p.engine.latest_time == -np.inf
    assert p.n_clamped == 0
    assert _burst(p) == 19.0


def test_the_default_skew_is_minutes_and_configurable():
    assert _prov().max_future_skew_s == 300.0
    p = _prov(max_future_skew_s=3600.0)
    p.features_for(_ev(1, 1200))  # 20 minutes ahead: inside one hour
    with pytest.raises(EventTimeError):
        p.features_for(_ev(2, 7200))
    with pytest.raises(EventTimeError):
        _prov().features_for(_ev(3, 301))
    _prov().features_for(_ev(4, 299))


def test_equal_time_events_hide_each_other_like_the_batch_table_then_show_up():
    p = _prov()
    a = p.features_for(_ev(1, 0))
    b = p.features_for(_ev(2, 0))
    c = p.features_for(_ev(3, 1))
    assert a["account_id_n_prior"].iloc[0] == 0.0
    assert b["account_id_n_prior"].iloc[0] == 0.0  # batch rule: a tie is not strictly earlier
    assert c["account_id_n_prior"].iloc[0] == 2.0


def test_a_late_event_sees_every_earlier_arrival_including_ties_at_the_clock():
    p = _prov()
    p.features_for(_ev(1, 10))
    p.features_for(_ev(2, 10))  # tie: invisible to event 1
    late = p.features_for(_ev(3, 5))  # processed at the clock, which both earlier events share
    assert late["account_id_n_prior"].iloc[0] == 2.0
    assert p.n_clamped == 1


PAIR_SPEC = FeatureSpec(entities=("account_id", "device_id"), rails=("card_cnp",), use_labels=False)
_WINDOWS = {"1h": 3600.0, "24h": 86400.0, "7d": 7 * 86400.0}
_TRAILING = 30 * 86400.0


def _reference_row(at: float, amount: float, acct: int, dev: int, seen: list[tuple[float, int, int, float]]) -> dict[str, float]:
    """Every column of the spec by brute force over the events visible to this one (no engine code)."""
    out = {
        "amount": amount,
        "log_amount": float(np.log1p(amount)),
        "hour": float((at % 86400.0) // 3600.0),
        "rail_card_cnp": 1.0,
    }
    for name, col, other in (("account_id", 1, 2), ("device_id", 2, 1)):
        key = acct if name == "account_id" else dev
        mine = [e for e in seen if e[col] == key]
        out[f"{name}_n_prior"] = float(sum(1 for e in mine if e[0] >= at - _TRAILING))
        out[f"{name}_secs_since_prev"] = at - max(e[0] for e in mine) if mine else np.nan
        mean = sum(e[3] for e in mine) / len(mine) if mine else np.nan
        out[f"{name}_amt_ratio"] = amount / mean if mine and mean > 0 else np.nan
        for w, secs in _WINDOWS.items():
            inside = [e for e in mine if e[0] >= at - secs]
            out[f"{name}_cnt_{w}"] = float(len(inside))
            out[f"{name}_amt_{w}"] = float(sum(e[3] for e in inside))
        other_name = "device_id" if name == "account_id" else "account_id"
        out[f"{name}_distinct_{other_name}"] = float(len({e[other] for e in mine if e[0] >= at - _TRAILING}))
    return out


def test_every_column_of_every_row_matches_a_brute_force_reference_on_a_shuffled_stream():
    """Independent reference for the clamp rules: a late event is stored at the clock and sees every earlier arrival (ties at
    the clock included); an on-time event sees only committed events, so ties at the clock stay hidden until the clock moves
    or a late event of any entity commits them. Late events AND the on-time rows after them are checked on all columns,
    pair features included."""
    rng = np.random.default_rng(3)
    n = 400
    offsets = np.cumsum(rng.choice([0, 0, 1, 5, 60, 300], n)).astype(float)  # a zero gap is an exact tie
    for i in rng.choice(np.arange(5, n), 90, replace=False):
        offsets[i] -= float(rng.integers(1, 2000))
    accounts = rng.integers(1, 4, n)
    devices = rng.integers(1, 4, n)
    amounts = rng.uniform(1, 500, n)
    p = IncrementalFeatureProvider(PAIR_SPEC, wall_clock=lambda: NOW, max_future_skew_s=1e9)
    clock = -np.inf
    committed: list[tuple[float, int, int, float]] = []
    pending: list[tuple[float, int, int, float]] = []
    n_late = n_on_time_after_late = n_tied_in_order = 0
    prev_late = False
    for i in range(n):
        ev = Event.model_validate(
            {
                "event_id": i,
                "event_time": _iso(float(offsets[i])),
                "account_id": int(accounts[i]),
                "device_id": int(devices[i]),
                "event_type": "payment",
                "rail": "card_cnp",
                "amount": float(amounts[i]),
            }
        )
        row = p.features_for(ev).iloc[0]
        t = NOW + float(offsets[i])
        late = t < clock
        if late or t > clock:
            committed += pending  # the clock moved, or a late event commits everything pending at the clock
            pending = []
        at = clock if late else t
        prior_clock, clock = clock, max(clock, t)
        want = _reference_row(at, float(amounts[i]), int(accounts[i]), int(devices[i]), committed)
        for col in p.columns:
            assert row[col] == pytest.approx(want[col], rel=1e-9, nan_ok=True), (i, col, bool(late))
        pending.append((at, int(accounts[i]), int(devices[i]), float(amounts[i])))
        n_late += late
        n_on_time_after_late += (not late) and prev_late
        n_tied_in_order += (not late) and t == prior_clock and any(e[0] == at for e in committed)
        prev_late = bool(late)
    assert n_late >= 60 and n_on_time_after_late >= 30
    assert n_tied_in_order >= 1  # an in-order tie that a late event of another entity made visible (the docs' caveat)
    assert p.n_clamped == n_late


def test_pending_events_at_one_instant_stay_bounded():
    p = _prov(max_pending=50)
    for i in range(500):
        p.features_for(_ev(i, 0))  # every event carries the same time
    assert len(p.engine._pending) <= 50
    assert p.fresh().engine.max_pending == 50


def test_the_service_provider_caps_pending_events_by_default_and_the_engine_does_not():
    assert IncrementalFeatureProvider(SPEC).engine.max_pending == 10_000
    assert incremental.IncrementalFeatureEngine(SPEC).max_pending is None


def test_a_replay_dated_years_ago_is_never_refused_by_the_wall_clock_check():
    p = IncrementalFeatureProvider(SPEC)  # the real wall clock: now is long after 2025
    for i in range(60):
        p.features_for(
            Event.model_validate(
                {
                    "event_id": i,
                    "event_time": datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=7 * i),
                    "account_id": 1,
                    "event_type": "payment",
                    "rail": "card_cnp",
                    "amount": 5.0,
                }
            )
        )
    assert p.n_clamped == 0


# -- one retry after a failure that follows the history write ---------------------------------------------------------------


class _FeatureScorer:
    """Records history through the provider, like the detector scorer, then returns a flagged score."""

    model_version = "feat-1"
    suggested_threshold = 0.0

    def __init__(self, provider: IncrementalFeatureProvider) -> None:
        self.provider = provider

    def score_event(self, event: Event) -> Score:
        self.provider.features_for(event)
        return Score(event_id=event.event_id, score=0.9, reasons=[], model_version=self.model_version)


class _FailOnce(AlertStore):
    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def add(self, score, event):  # noqa: ANN001
        if self.fail:
            self.fail = False
            raise OSError("disk full")
        return super().add(score, event)


def test_a_retry_after_a_failure_behind_the_history_write_enters_history_once():
    prov = _prov()
    svc = DecisionService(_FeatureScorer(prov), store=_FailOnce(), alert_threshold=0.5)
    ev = _ev(7, 0)
    with pytest.raises(OSError, match="disk full"):
        svc.score(ev)
    again = svc.score(ev)  # the client's retry
    assert again.event_id == 7
    assert prov.engine.n_events == 1
    assert svc.store.counts()["open"] == 1
    nxt = svc.scorer.provider.features_for(_ev(8, 5))  # type: ignore[attr-defined]
    assert nxt["account_id_n_prior"].iloc[0] == 1.0


# -- naive times over HTTP ----------------------------------------------------------------------------------------------------


def _client():
    return TestClient(create_app(_FeatureScorer(_prov()), api_keys=[KEY]))


def _post(c, i, text):
    return c.post("/v1/score", json=payload(i, event_time=text), headers={"X-API-Key": KEY})


def test_a_naive_local_time_ahead_of_utc_is_a_clear_422_and_moves_nothing():
    c = _client()
    r = _post(c, 1, "2026-06-01T21:00:00")  # nine hours ahead if read as UTC: a UTC+9 client's local clock
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "ahead of the server clock" in detail and "UTC" in detail and "offset" in detail
    assert _post(c, 2, "2026-06-01T12:00:00").status_code == 200  # the clock was not moved


def test_a_naive_time_is_read_as_utc_and_an_aware_local_time_is_exact():
    c = _client()
    assert _post(c, 1, "2026-06-01T12:00:00").status_code == 200  # naive = UTC, the documented rule
    assert _post(c, 2, "2026-06-01T21:00:00+09:00").status_code == 200  # the same instant, with its offset
    assert _post(c, 3, "2026-06-01T12:00:00Z").status_code == 200
