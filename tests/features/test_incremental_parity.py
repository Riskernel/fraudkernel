"""Batch and incremental features give the same numbers on a replay (a training and serving check)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from toy import DAY, toy_world  # noqa: E402

from fraudkernel import sim  # noqa: E402
from fraudkernel.features import (  # noqa: E402
    FeatureSpec,
    IncrementalFeatureEngine,
    OutOfOrderError,
    batch_features,
    check_parity,
    replay_features,
)
from fraudkernel.features import incremental as inc_mod  # noqa: E402
from fraudkernel.schema import Event  # noqa: E402


def _assert_ok(df, spec=None):
    rep = check_parity(df, spec)
    assert rep.ok, rep.summary()
    return rep


def test_toy_world_replay_matches_batch():
    rep = _assert_ok(toy_world(3000))
    assert rep.n_columns > 20 and rep.n_rows == 3000


def test_simulator_replay_matches_batch():
    for scenario in ("promo_abuse", "app_scam_mules"):
        df = sim.make(scenario, seed=3, n_events=2500, view="observable")
        spec = FeatureSpec.from_frame(df)
        assert len(spec.entities) >= 3
        _assert_ok(df, spec)


def test_default_batch_engine_files_missing_ids_under_the_first_entity():
    # the legacy behaviour the frozen fk-bench-v1 numbers rely on, and why batch_features turns it off
    from fraudkernel.features import build_features

    df = pd.DataFrame(
        {
            "event_id": [0, 1, 2],
            "event_time": [10.0, 20.0, 30.0],
            "account_id": [5, 6, 5],
            "device_id": [-1, -1, 4],
            "amount": [1.0, 1.0, 1.0],
        }
    )
    legacy = build_features(df, entities=["account_id", "device_id"], use_labels=False, pair_features=False)
    strict = build_features(df, entities=["account_id", "device_id"], use_labels=False, pair_features=False, exclude_missing=True)
    assert legacy.loc[2, "device_id_n_prior"] == 2.0  # two events with no device counted against device 4
    assert strict.loc[2, "device_id_n_prior"] == 0.0


def test_pruning_does_not_change_numbers(monkeypatch):
    monkeypatch.setattr(inc_mod, "_PRUNE_MIN", 1)
    df = toy_world(4000)
    df["event_time"] = df["event_time"] * 4.0  # 120 days: old events fall out of every window
    _assert_ok(df)


def _frame(rows):
    cols = ["event_id", "event_time", "account_id", "device_id", "amount", "rail", "observed_label", "label_time"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def test_hand_made_edge_cases():
    nan = math.nan
    rows = [
        # ties on one account (must not see each other), negative / missing ids, an unknown rail, a label landing exactly at t
        (0, 100.0, 1, 7, 10.0, "card_cnp", 1.0, 400.0),
        (1, 100.0, 1, 7, 20.0, "card_cnp", nan, nan),
        (2, 100.0, 1, -1, 30.0, "ach", nan, nan),
        (3, 250.0, 1, 8, 5.0, "ach", 0.0, 900.0),
        (4, 400.0, 1, 7, 0.0, "ach", nan, nan),  # label of event 0 arrives exactly now: not visible
        (5, 400.5, 1, 7, 40.0, "ach", nan, nan),  # visible now
        (6, 500.0, -1, 9, 1.0, "wire", nan, nan),  # no account
        (7, 500.0, 2, nan, 2.0, "wire", nan, nan),  # no device
        (8, 3600.0 + 100.0, 1, 7, 3.0, "card_cnp", nan, nan),  # exactly one hour after event 0
        (9, 100.0 + 30 * DAY, 1, 7, 3.0, "ach", nan, nan),  # exactly the 30-day edge of event 0
    ]
    df = _frame(rows)
    spec = FeatureSpec.from_frame(df)
    X = batch_features(df, spec)
    assert X.loc[1, "account_id_cnt_1h"] == 0 and X.loc[2, "account_id_cnt_1h"] == 0  # ties are invisible
    assert X.loc[4, "account_id_known_fraud"] == 0 and X.loc[5, "account_id_known_fraud"] == 1
    rep = _assert_ok(df, spec)
    assert rep.n_rows == 10
    # a spec made from only some rails: the others are all zeros in both engines
    narrow = FeatureSpec(entities=spec.entities, rails=("ach",))
    _assert_ok(df, narrow)
    assert replay_features(df, narrow)["rail_ach"].sum() == (df["rail"] == "ach").sum()


def test_shuffled_row_order_and_non_default_index():
    df = toy_world(1500).sample(frac=1.0, random_state=2)
    df.index = df.index + 5000
    _assert_ok(df)


def test_event_objects_work_like_rows():
    df = toy_world(300)
    spec = FeatureSpec.from_frame(df, use_labels=False)
    eng = IncrementalFeatureEngine(spec)
    ref = batch_features(df, spec)
    for i, r in df.iterrows():
        ev = Event(
            event_id=int(r.event_id),
            event_time=pd.Timestamp(r.event_time, unit="s").to_pydatetime(),
            account_id=int(r.account_id),
            device_id=int(r.device_id),
            event_type="purchase",
            rail="card_cnp" if r.rail == "card" else "instant",
            amount=float(r.amount),
        )
        got = eng.process({**ev.model_dump(), "event_time": float(r.event_time), "rail": r.rail})
        assert got["account_id_cnt_1h"] == ref.loc[i, "account_id_cnt_1h"]
    # a real Event object (a datetime, a rail enum value) is read too
    eng2 = IncrementalFeatureEngine(
        FeatureSpec(entities=("account_id",), rails=("card_cnp",), use_labels=False, pair_features=False)
    )
    out = eng2.process(
        Event(
            event_id=1,
            event_time=pd.Timestamp("2026-01-01").to_pydatetime(),
            account_id=5,
            event_type="purchase",
            rail="card_cnp",
            amount=9.0,
        )
    )
    assert out["rail_card_cnp"] == 1.0 and out["account_id_cnt_1h"] == 0.0


def test_out_of_order_and_peek():
    spec = FeatureSpec(entities=("account_id",), use_labels=False, pair_features=False)
    eng = IncrementalFeatureEngine(spec)
    base = {"account_id": 1, "amount": 5.0, "rail": "ach"}
    eng.process({**base, "event_time": 100.0})
    before = eng.peek({**base, "event_time": 200.0})
    again = eng.peek({**base, "event_time": 200.0})  # peek records nothing
    assert before == again and before["account_id_cnt_1h"] == 1.0
    with pytest.raises(OutOfOrderError):
        eng.process({**base, "event_time": 50.0})
    with pytest.raises(ValueError):
        eng.peek({**base, "event_time": math.nan})


def test_label_for_unknown_event_needs_entities():
    spec = FeatureSpec(entities=("account_id",), pair_features=False)
    eng = IncrementalFeatureEngine(spec)
    with pytest.raises(KeyError):
        eng.observe_label(99, 1.0, 5.0)
    eng.observe_label(99, 1.0, 5.0, entities={"account_id": 3})
    eng.observe_label(99, 0.0, 5.0)  # a legit label changes nothing and needs no entities
    out = eng.peek({"account_id": 3, "amount": 1.0, "rail": "ach", "event_time": 6.0})
    assert out["account_id_known_fraud"] == 1.0
    assert np.isnan(eng.peek({"account_id": -1, "amount": 1.0, "rail": "ach", "event_time": 6.0})["account_id_known_fraud"])


def test_spec_columns_match_batch_columns_and_labels_required():
    df = toy_world(500)
    spec = FeatureSpec.from_frame(df)
    assert list(batch_features(df, spec).columns) == spec.columns
    with pytest.raises(ValueError):
        batch_features(df.drop(columns=["label_time"]), spec)
    assert FeatureSpec.from_frame(df.drop(columns=["label_time"])).use_labels is False
