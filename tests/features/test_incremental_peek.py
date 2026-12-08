"""The incremental engine's peek leaves no trace, and its state does not grow where the docs say it does not."""

from __future__ import annotations

import pytest

from fraudkernel.features import FeatureSpec, IncrementalFeatureEngine

DAY = 86400.0
SPEC = FeatureSpec(entities=("account_id", "device_id"), rails=("a",), use_labels=False)


def ev(eid: int, t: float, account: int, device: int = -1, amount: float = 10.0) -> dict:
    return {"event_id": eid, "event_time": t, "account_id": account, "device_id": device, "amount": amount, "rail": "a"}


def test_peek_far_in_the_future_does_not_move_the_clock():
    a, b = IncrementalFeatureEngine(SPEC), IncrementalFeatureEngine(SPEC)
    for e in (ev(1, 0.0, 1, 7), ev(2, 10.0, 2, 7)):
        a.process(e)
        b.process(e)
    a.peek(ev(99, 400 * DAY, 3, 7))  # a peek a year ahead records nothing and must not advance anything
    later = ev(3, 20.0, 3, 7)
    assert a.process(later) == b.process(later)  # no OutOfOrderError, same features as the engine that never peeked
    assert a.latest_time == b.latest_time == 20.0


def test_peek_does_not_trim_pair_history():
    a, b = IncrementalFeatureEngine(SPEC), IncrementalFeatureEngine(SPEC)
    for e in (ev(1, 0.0, 1, 7), ev(2, 5.0, 2, 7)):
        a.process(e)
        b.process(e)
    a.peek(ev(99, 100 * DAY, 3, 7))  # looks past the 30-day window of both events
    probe = ev(3, 6.0, 3, 7)
    assert a.process(probe) == b.process(probe)


def test_peek_after_events_at_the_latest_time_sees_them_only_when_later():
    eng = IncrementalFeatureEngine(SPEC)
    eng.process(ev(1, 10.0, 1))
    same = eng.peek(ev(2, 10.0, 1))
    later = eng.peek(ev(3, 11.0, 1))
    assert same["account_id_n_prior"] == 0.0 and later["account_id_n_prior"] == 1.0
    assert eng.latest_time == 10.0


def test_no_per_event_memory_without_labels():
    eng = IncrementalFeatureEngine(SPEC)
    for i in range(200):
        eng.process(ev(i, float(i), i % 5))
    assert len(eng._event_keys) == 0  # labels are off, so nothing needs to find an event's entities again


def test_label_lists_are_trimmed_to_the_window():
    spec = FeatureSpec(entities=("account_id",), rails=("a",), use_labels=True, pair_features=False)
    eng = IncrementalFeatureEngine(spec)
    eng.process(ev(1, 0.0, 1))
    eng.observe_label(1, 1, 5.0)
    eng.process(ev(2, 100 * DAY, 1))
    eng.observe_label(2, 1, 100 * DAY + 1.0)
    assert len(eng._fraud_labels["account_id"][1]) == 1  # the label from day zero can never count again


def test_non_finite_amount_is_refused_before_any_state_changes():
    eng = IncrementalFeatureEngine(SPEC)
    eng.process(ev(1, 0.0, 1))
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            eng.process(ev(2, 5.0, 1, amount=bad))
    assert eng.latest_time == 0.0 and eng.n_events == 1


def test_large_ids_keep_their_identity():
    eng = IncrementalFeatureEngine(SPEC)
    big = 2**53 - 1
    eng.process(ev(1, 0.0, big))
    other = eng.process(ev(2, 1.0, big - 1))
    same = eng.process(ev(3, 2.0, big))
    assert other["account_id_n_prior"] == 0.0 and same["account_id_n_prior"] == 1.0
