"""Ties at one instant: the engine matches the batch table with no cap, and a cap is an opt-in for a service."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel.features import FeatureSpec, IncrementalFeatureEngine, check_parity

SPEC = FeatureSpec(entities=("account_id",), rails=("a",), use_labels=False, pair_features=False)


def _ties(n: int, accounts: int) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "event_id": np.arange(n),
            "event_time": np.full(n, 1_700_000_000.0),  # one instant (a coarse clock, as in hourly datasets)
            "account_id": np.arange(n) % accounts,
            "amount": rng.uniform(1, 100, n),
            "rail": "a",
        }
    )


def test_twelve_thousand_ties_at_one_instant_match_batch():
    rep = check_parity(_ties(12_000, 50), SPEC)
    assert rep.ok, rep.summary()
    assert rep.n_rows == 12_000


def test_the_engine_has_no_cap_by_default():
    eng = IncrementalFeatureEngine(SPEC)
    for i in range(300):
        row = eng.process({"event_id": i, "event_time": 5.0, "account_id": 1, "amount": 1.0, "rail": "a"})
        assert row["account_id_n_prior"] == 0.0  # a tie never sees the events before it
    assert len(eng._pending) == 300


def test_an_opt_in_cap_commits_pending_events_and_bounds_memory():
    eng = IncrementalFeatureEngine(SPEC, max_pending=50)
    seen = []
    for i in range(120):
        seen.append(eng.process({"event_id": i, "event_time": 5.0, "account_id": 1, "amount": 1.0, "rail": "a"}))
        assert len(eng._pending) <= 50
    assert seen[49]["account_id_n_prior"] == 0.0  # the event that reaches the cap does not see itself or earlier ties
    assert seen[50]["account_id_n_prior"] == 50.0  # the next one sees the committed batch


def test_a_non_positive_cap_is_refused():
    with pytest.raises(ValueError):
        IncrementalFeatureEngine(SPEC, max_pending=0)
