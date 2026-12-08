"""SequenceView: histories are strictly earlier events of the same entity, left padded, never holding labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel import bench
from fraudkernel.features.schema import to_seconds
from fraudkernel.seq import SequenceView


def _hand() -> pd.DataFrame:
    """Account 1 has events at t=1..5 (ids 100..104) plus id 200 tied with id 103 at t=4; account 2 has two events."""
    return pd.DataFrame(
        {
            "event_id": [100, 101, 102, 103, 200, 104, 300, 301, 400],
            "event_time": [1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 2.5, 4.5, 6.0],
            "account_id": [1, 1, 1, 1, 1, 1, 2, 2, -1],
            "device_id": [9, 9, 9, 9, 9, 9, 8, 9, 7],
            "amount": [10.0, 20.0, np.nan, 40.0, 41.0, 50.0, 1.0, 2.0, 3.0],
            "geo_km": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
            "counterparty_type": ["merchant", "account", None, "merchant", "merchant", "account", "merchant", "account", "none"],
        }
    )


def _row(ev: pd.DataFrame, event_id: int) -> int:
    return int(np.flatnonzero(ev["event_id"].to_numpy() == event_id)[0])


def _view(ev: pd.DataFrame, **kw) -> SequenceView:
    return SequenceView(ev, numeric=("amount", "geo_km"), categorical=("counterparty_type",), **kw)


def test_history_is_strictly_earlier_events_of_the_same_entity_left_padded():
    ev = _hand()
    v = _view(ev, n=5)
    b = v.batch([_row(ev, 103)], n=5)
    assert b.event_ids.tolist() == [[-1, -1, 100, 101, 102]]  # the tied event 200 and the event itself are absent
    assert b.mask.tolist() == [[False, False, True, True, True]]
    assert b.lengths.tolist() == [3]
    assert b.age.tolist() == [[0.0, 0.0, 3.0, 2.0, 1.0]]
    assert b.gaps.tolist() == [[0.0, 0.0, 0.0, 1.0, 1.0]]
    assert b.age[b.mask].min() > 0


def test_ties_see_identical_histories():
    ev = _hand()
    v = _view(ev, n=4)
    b = v.batch([_row(ev, 103), _row(ev, 200)])
    assert np.array_equal(b.event_ids[0], b.event_ids[1]) and (b.event_ids[0] != 103).all() and (b.event_ids[0] != 200).all()


def test_batch_window_n_chooses_the_last_events():
    ev = _hand()
    v = _view(ev, n=5)
    last = _row(ev, 104)
    b2 = v.batch([last], n=2)
    assert sorted(b2.event_ids[0].tolist()) == [103, 200]  # the two tied events are the most recent before t=5
    assert v.batch([last], n=3).event_ids[0, 0] == 102
    assert v.batch([last]).event_ids.shape == (1, 5)  # default window is the constructor's n
    assert v.batch([last], n=8).mask.sum() == 5 and v.batch([last], n=8).event_ids.shape == (1, 8)
    with pytest.raises(ValueError, match="at least 1"):
        v.batch([last], n=0)
    with pytest.raises(ValueError, match="at least 1"):
        _view(ev, n=0)


def test_default_positions_cover_every_scored_row_and_rows_subset_works():
    ev = _hand()
    v = _view(ev, n=3)
    assert len(v) == len(ev) and v.batch().event_ids.shape == (len(ev), 3)
    sub = _view(ev, n=3, rows=np.array([_row(ev, 104), _row(ev, 400)]))
    assert len(sub) == 2
    b = sub.batch()
    assert b.event_ids[1].tolist() == [-1, -1, -1]  # entity id below 0: empty history
    assert sub.lengths.tolist() == [3, 0]
    assert b.event_ids[0].tolist() == v.batch([_row(ev, 104)]).event_ids[0].tolist()


def test_padding_values_and_missing_values():
    ev = _hand()
    v = _view(ev, n=4)
    b = v.batch([_row(ev, 104)], n=6)
    assert b.numeric.dtype == np.float32 and b.categorical.dtype == np.int32
    assert b.numeric.shape == (1, 6, 2) and b.categorical.shape == (1, 6, 1)
    pad = ~b.mask[0]
    assert pad.sum() == 0 or (b.numeric[0][pad] == 0).all()
    b = v.batch([_row(ev, 102)], n=6)  # two earlier events: four padding positions
    pad = ~b.mask[0]
    assert pad.sum() == 4 and (b.numeric[0][pad] == 0).all() and (b.categorical[0][pad] == 0).all()
    assert (b.age[0][pad] == 0).all() and (b.gaps[0][pad] == 0).all() and (b.event_ids[0][pad] == -1).all()
    # event 102 has a missing amount: it stays NaN where it is a real history event, and a missing category is code 0
    b = v.batch([_row(ev, 103)], n=3)
    assert np.isnan(b.numeric[0, 2, 0]) and b.numeric[0, 2, 1] == 2.5 and b.categorical[0, 2, 0] == 0 and b.mask[0, 2]
    cats = v.categories["counterparty_type"]
    assert b.categorical[0, 0, 0] == cats.index("merchant") + 1 and b.categorical[0, 1, 0] == cats.index("account") + 1


def test_other_entity_columns_group_histories():
    ev = _hand()
    v = _view(ev, entity="device_id", n=3)
    assert sorted(v.batch([_row(ev, 301)]).event_ids[0].tolist()) == [102, 103, 200]  # device 9, last 3 before t=4.5
    assert v.batch([_row(ev, 300)]).event_ids[0].tolist() == [-1, -1, -1]  # device 8 has no earlier event
    with pytest.raises(ValueError, match="entity must be one of"):
        _view(ev, entity="amount")


def test_histories_match_a_brute_force_scan_on_simulated_streams():
    ev = bench.load("app_scam_mules", 0, n_events=3000).stream.copy()
    ev["event_time"] = ev["event_time"].dt.floor("D")  # many ties
    sec = to_seconds(ev["event_time"])
    n = 6
    for entity in ("account_id", "device_id"):
        v = SequenceView(ev, entity=entity, n=n)
        b = v.batch()
        ent = ev[entity].to_numpy()
        ids = ev["event_id"].to_numpy()
        rng = np.random.default_rng(0)
        for i in rng.choice(len(ev), size=150, replace=False):
            cand = np.flatnonzero((ent == ent[i]) & (sec < sec[i]))
            cand = cand[np.argsort(sec[cand], kind="stable")][-n:]
            got = b.event_ids[i][b.mask[i]]
            assert got.tolist() == ids[cand].tolist()
            assert (b.event_ids[i][~b.mask[i]] == -1).all()
            assert np.allclose(b.age[i][b.mask[i]], sec[i] - sec[cand])


def _mutate_from(ev: pd.DataFrame, t0: float) -> pd.DataFrame:
    out = ev.copy()
    late = to_seconds(out["event_time"]) >= t0
    out.loc[late, "account_id"] = out.loc[late, "account_id"] + 1
    out.loc[late, "amount"] = out.loc[late, "amount"] * 3 + 1
    out.loc[late, "geo_km"] = 999.0
    extra = out.loc[late].head(20).copy()
    extra["event_id"] = np.arange(10**7, 10**7 + len(extra))
    return pd.concat([out, extra], ignore_index=True)


def test_changing_later_events_leaves_the_histories_at_t_unchanged():
    ev = bench.load("cnp_card_testing", 0, n_events=3000).stream
    sec = to_seconds(ev["event_time"])
    t0 = float(np.quantile(sec, 0.6))
    early = np.flatnonzero(sec < t0)
    mut = _mutate_from(ev, t0)
    a = SequenceView(ev, n=16, rows=early).batch()
    b = SequenceView(mut, n=16, rows=early).batch()  # the first len(ev) rows of mut line up with ev
    for name in ("numeric", "categorical", "gaps", "age", "mask", "event_ids"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def test_a_history_holds_no_label_and_never_the_scored_event():
    ev = _hand()
    labelled = ev.assign(is_fraud=1, observed_label=1.0, loss_usd=5.0, label_time=3.0)
    a = _view(labelled, n=4).batch()
    b = _view(ev, n=4).batch()
    np.testing.assert_array_equal(a.numeric, b.numeric)
    np.testing.assert_array_equal(a.event_ids, b.event_ids)
    for col in ("is_fraud", "observed_label", "loss_usd", "label_time", "case_id"):
        with pytest.raises(ValueError, match="not observable"):
            SequenceView(labelled.assign(case_id=1), numeric=(col,), categorical=())
    assert (a.event_ids != ev["event_id"].to_numpy()[:, None]).all()
    sec = to_seconds(ev["event_time"])
    t_hist = pd.Series(sec, index=ev["event_id"]).reindex(a.event_ids.ravel()).to_numpy().reshape(a.event_ids.shape)
    assert (np.where(a.mask, t_hist < sec[:, None], True)).all()
    with pytest.raises(ValueError, match="event_id"):
        SequenceView(ev.drop(columns=["event_id"]), numeric=("amount",), categorical=())


def test_building_and_batching_200k_events_is_fast(load_factor):
    import time

    rng = np.random.default_rng(0)
    n = 200_000
    ev = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "event_time": np.sort(rng.uniform(0, 30 * 86400, n)),
            "account_id": rng.integers(0, 20_000, n),
            "amount": rng.lognormal(3, 1, n),
            "geo_km": rng.random(n) * 100,
            "counterparty_type": pd.Categorical(rng.choice(["merchant", "account", "external", "none"], n)),
        }
    )
    t0 = time.perf_counter()
    v = SequenceView(ev, n=64)
    b = v.batch(np.arange(0, n, 40))  # 5,000 scored events
    assert b.numeric.shape == (5000, 64, 2)
    assert time.perf_counter() - t0 < 10 * load_factor()
