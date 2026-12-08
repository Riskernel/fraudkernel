"""Tests for point-in-time RingResolver, ring_features, IncrementalRingTracker and exact batch/streaming parity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.graph import (
    RING_FEATURE_COLUMNS,
    GraphIndex,
    IncrementalRingTracker,
    RingResolver,
    check_ring_parity,
    ring_features,
)
from fraudkernel.schema import EntityAttribute, hash_attribute


def _ts(seconds: float) -> pd.Timestamp:
    return pd.Timestamp("2026-01-01") + pd.to_timedelta(seconds, unit="s")


def _sample_stream() -> pd.DataFrame:
    base = pd.Timestamp("2026-01-01")
    rows = [
        # Account 10 & 20 share device 500; account 20 & 30 share ip 700 -> ring {10, 20, 30}.
        # Account 40 is isolated on device 501.
        dict(
            event_id=1,
            event_time=base + pd.Timedelta(seconds=100),
            account_id=10,
            device_id=500,
            ip_id=701,
            counterparty_id=900,
            counterparty_type="merchant",
            amount=50.0,
            observed_label=1,
            label_time=base + pd.Timedelta(seconds=250),
        ),
        dict(
            event_id=2,
            event_time=base + pd.Timedelta(seconds=200),
            account_id=20,
            device_id=500,
            ip_id=700,
            counterparty_id=900,
            counterparty_type="merchant",
            amount=80.0,
            observed_label=np.nan,
            label_time=pd.NaT,
        ),
        # Tie at t=200: must NOT see event 2!
        dict(
            event_id=3,
            event_time=base + pd.Timedelta(seconds=200),
            account_id=30,
            device_id=502,
            ip_id=700,
            counterparty_id=901,
            counterparty_type="external",
            amount=120.0,
            observed_label=np.nan,
            label_time=pd.NaT,
        ),
        # At t=300: account 10's fraud label arrived at t=250 -> account 20 sharing device 500 sees ring_2hop_known_fraud == 1.
        dict(
            event_id=4,
            event_time=base + pd.Timedelta(seconds=300),
            account_id=20,
            device_id=500,
            ip_id=700,
            counterparty_id=900,
            counterparty_type="merchant",
            amount=60.0,
            observed_label=np.nan,
            label_time=pd.NaT,
        ),
        dict(
            event_id=5,
            event_time=base + pd.Timedelta(seconds=400),
            account_id=40,
            device_id=501,
            ip_id=702,
            counterparty_id=-1,
            counterparty_type="none",
            amount=15.0,
            observed_label=np.nan,
            label_time=pd.NaT,
        ),
        # Missing device/ip/account edge cases
        dict(
            event_id=6,
            event_time=base + pd.Timedelta(seconds=500),
            account_id=30,
            device_id=-1,
            ip_id=700,
            counterparty_id=901,
            counterparty_type="external",
            amount=200.0,
            observed_label=np.nan,
            label_time=pd.NaT,
        ),
    ]
    return pd.DataFrame(rows)


def test_ring_resolver_strictly_before_and_supernode_filtering():
    df = _sample_stream()
    attrs = [
        EntityAttribute(
            entity_type="account",
            entity_id=30,
            name="phone",
            value_hash=hash_attribute("phone", "+15550001"),
            first_seen=datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc),
        ),
        EntityAttribute(
            entity_type="account",
            entity_id=40,
            name="phone",
            value_hash=hash_attribute("phone", "+15550001"),
            first_seen=datetime(2026, 1, 1, 0, 5, 30, tzinfo=timezone.utc),
        ),
    ]
    resolver = RingResolver(max_entity_degree=10)
    # Before t=200s: only account 10 exists.
    m_early = resolver.as_of(df, _ts(200.0), attributes=attrs)
    assert m_early.summary() == {"n_accounts": 2, "n_rings": 2, "multi_account_rings": 0, "largest_ring": 1}
    assert m_early.members_of(10).tolist() == [10]
    assert m_early.ring_of([999]).tolist() == [-1]
    assert m_early.size_of([999]).tolist() == [1]

    # At t=350s: 10-20 share dev 500, 20-30 share ip 700, and 30-40 share phone (first_seen <= 330s) -> 4-account ring!
    m_mid = resolver.as_of(df, _ts(350.0), attributes=attrs)
    assert m_mid.members_of(10).tolist() == [10, 20, 30, 40]
    assert m_mid.ring_of([10, 20, 30, 40]).tolist() == [10, 10, 10, 10]
    assert m_mid.size_of([10, 40]).tolist() == [4, 4]
    assert m_mid.summary()["multi_account_rings"] == 1

    # Super-node cap=2 excludes any entity with >2 accounts (add a 3rd account on dev 500 to verify).
    extra = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    dict(
                        event_id=7,
                        event_time=_ts(210),
                        account_id=50,
                        device_id=500,
                        ip_id=799,
                        counterparty_id=-1,
                        counterparty_type="none",
                        amount=10.0,
                        observed_label=np.nan,
                        label_time=pd.NaT,
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    strict = RingResolver(max_entity_degree=2, link_kinds=("device",))
    m_cap = strict.as_of(extra, _ts(250.0))
    # Device 500 has 3 accounts (10, 20, 50) > max_entity_degree=2 -> NOT merged!
    assert m_cap.size_of([10, 20, 50]).tolist() == [1, 1, 1]


def test_ring_features_semantics_and_zero_future_leakage():
    df = _sample_stream()
    attrs = [
        EntityAttribute(
            entity_type="account",
            entity_id=10,
            name="email",
            value_hash=hash_attribute("email", "ring@example.com"),
            first_seen=datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
        ),
        EntityAttribute(
            entity_type="account",
            entity_id=20,
            name="email",
            value_hash=hash_attribute("email", "ring@example.com"),
            first_seen=datetime(2026, 1, 1, 0, 4, tzinfo=timezone.utc),
        ),
    ]
    rf = ring_features(df, GraphIndex(df), attributes=attrs)
    assert tuple(rf.columns) == RING_FEATURE_COLUMNS
    # Row 0 (t=100, acct 10, dev 500): new device & new cp, no prior peers, 0 tainted.
    assert rf.loc[0, "is_new_device_for_account"] == 1.0
    assert rf.loc[0, "device_ring_accounts"] == 0.0
    assert rf.loc[0, "ring_2hop_known_fraud"] == 0.0
    # Row 1 (t=200, acct 20, dev 500): sees acct 10 on dev 500, label of acct 10 hasn't arrived until t=250!
    assert rf.loc[1, "device_ring_accounts"] == 1.0
    assert rf.loc[1, "ring_2hop_known_fraud"] == 0.0
    assert rf.loc[1, "ring_shared_attr_degree"] == 0.0  # attr for acct 20 first_seen at t=240
    # Row 2 (t=200 tie with row 1, acct 30, ip 700): tie excluded -> ip_ring_accounts == 0.
    assert rf.loc[2, "ip_ring_accounts"] == 0.0
    # Row 3 (t=300, acct 20, dev 500): NOT new device, acct 10 label arrived at t=250 -> 2-hop known fraud == 1, shared attr == 1!
    assert rf.loc[3, "is_new_device_for_account"] == 0.0
    assert rf.loc[3, "ring_2hop_known_fraud"] == 1.0
    assert rf.loc[3, "ring_shared_attr_degree"] == 1.0
    # Row 5 (device_id == -1): device features are NaN.
    assert np.isnan(rf.loc[5, "is_new_device_for_account"])
    assert np.isnan(rf.loc[5, "device_ring_accounts"])

    # Future-rewrite leakage check: corrupt everything after t=250 -> rows at t<=250 MUST NOT MOVE!
    corrupted = df.copy()
    future = corrupted["event_time"] > _ts(250.0)
    corrupted.loc[future, "device_id"] = 500
    corrupted.loc[future, "observed_label"] = 1
    corrupted.loc[future, "label_time"] = _ts(260.0)
    rf_corr = ring_features(corrupted, attributes=attrs)
    past = df["event_time"] <= _ts(250.0)
    pd.testing.assert_frame_equal(rf.loc[past], rf_corr.loc[past])


def test_ring_batch_vs_incremental_exact_parity_on_simulated_and_edge_streams():
    # Edge stream with ties, missing entities, late labels, and attributes (shuffled order!).
    df = _sample_stream()
    attrs = [
        EntityAttribute(
            entity_type="account",
            entity_id=10,
            name="email",
            value_hash=hash_attribute("email", "a@b.com"),
            first_seen=datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
        ),
        EntityAttribute(
            entity_type="account",
            entity_id=20,
            name="email",
            value_hash=hash_attribute("email", "a@b.com"),
            first_seen=datetime(2026, 1, 1, 0, 4, tzinfo=timezone.utc),
        ),
    ]
    shuffled = df.sample(frac=1.0, random_state=7)
    rep = check_ring_parity(shuffled, attributes=attrs)
    assert rep.equal, rep.mismatches
    assert rep.max_abs_diff <= 1e-12

    # Real simulated scenario stream with late labels, super-nodes and bursts.
    sim_df = fraudkernel.make("ato_payout_change", seed=3, n_events=2_500)
    rep_sim = check_ring_parity(sim_df, max_entity_degree=20)
    assert rep_sim.equal, rep_sim.mismatches
    assert rep_sim.n_rows == len(sim_df) and rep_sim.n_columns == len(RING_FEATURE_COLUMNS)


def test_ring_validation_errors_and_empty_inputs():
    with pytest.raises(ValueError, match="max_entity_degree"):
        RingResolver(max_entity_degree=1)
    with pytest.raises(ValueError, match="trailing_window"):
        RingResolver(trailing_window=0)
    with pytest.raises(ValueError, match="windows"):
        IncrementalRingTracker(short_window=-1)
    with pytest.raises(ValueError, match="max_entity_degree"):
        IncrementalRingTracker(max_entity_degree=1)

    empty = _sample_stream().iloc[:0]
    assert ring_features(empty).shape == (0, len(RING_FEATURE_COLUMNS))
    assert RingResolver().as_of(empty, _ts(100)).summary()["n_accounts"] == 0

    tracker = IncrementalRingTracker()
    tracker.process(_sample_stream().iloc[1].to_dict())
    with pytest.raises(ValueError, match="earlier"):
        tracker.process(_sample_stream().iloc[0].to_dict())
    with pytest.raises(KeyError, match="was not seen"):
        tracker.observe_label(999999, 1, _ts(300))
    # Non-fraud labels are silently ignored.
    tracker.observe_label(999999, 0, _ts(300))
    assert tracker.latest_time > 0
    # Unused helper timedelta check
    assert datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=1) > datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_ring_extra_edge_cases_label_stream_tz_and_event_object():
    from fraudkernel.schema import Event

    df = _sample_stream()
    # Explicit label_stream using event_id mapping & account_id direct mapping
    ls_ev = pd.DataFrame({"event_id": [1], "label": [1], "label_time": [_ts(250.0)]})
    ls_acc = pd.DataFrame({"account_id": [10], "observed_label": [1], "label_time": [_ts(250.0)]})
    df_no_lbl = df.drop(columns=["observed_label", "label_time"])
    rf1 = ring_features(df_no_lbl, label_stream=ls_ev)
    rf2 = ring_features(df_no_lbl, label_stream=ls_acc)
    pd.testing.assert_frame_equal(rf1, rf2)
    assert rf1.loc[3, "ring_2hop_known_fraud"] == 1.0
    assert check_ring_parity(df_no_lbl, label_stream=ls_ev).equal
    assert check_ring_parity(df_no_lbl, label_stream=ls_acc).equal

    # Timezone-aware timestamps work seamlessly in RingResolver and ring_features.
    df_tz = df.copy()
    df_tz["event_time"] = df_tz["event_time"].dt.tz_localize("UTC")
    df_tz["label_time"] = df_tz["label_time"].dt.tz_localize("UTC")
    rf_tz = ring_features(df_tz)
    assert rf_tz.loc[3, "ring_2hop_known_fraud"] == 1.0
    m_tz = RingResolver(trailing_window=500.0).as_of(df_tz, pd.Timestamp("2026-01-01 00:05:50", tz="UTC"))
    assert m_tz.summary()["n_accounts"] >= 3

    # Streaming tracker accepts typed Event objects and missing account_id=-1 rows.
    tracker = IncrementalRingTracker()
    ev_obj = Event(
        event_id=99,
        event_time=datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
        account_id=1,
        device_id=5,
        ip_id=6,
        counterparty_id=7,
        counterparty_type="merchant",
        event_type="purchase",
        rail="card_cnp",
        amount=10.0,
    )
    out = tracker.process(ev_obj)
    assert out["is_new_device_for_account"] == 1.0
    neg_row = {
        "event_id": 100,
        "event_time": datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc),
        "account_id": -1,
        "device_id": 5,
        "ip_id": -1,
        "counterparty_id": -1,
        "counterparty_type": "none",
    }
    out_neg = tracker.process(neg_row)
    assert np.isnan(out_neg["account_burst_ratio"]) and out_neg["device_ring_accounts"] == 1.0

    # Validation errors on ring_features
    with pytest.raises(ValueError, match="windows"):
        ring_features(df, short_window=0.0)
    with pytest.raises(ValueError, match="max_entity_degree"):
        ring_features(df, max_entity_degree=1)
    bad_t = df.copy()
    bad_t.loc[0, "event_time"] = pd.NaT
    with pytest.raises(ValueError, match="missing"):
        ring_features(bad_t)


def test_ring_exact_key_precision_high_entity_ids_one_year_span():
    # Regression for P1-FK2: large entity IDs over a 1-year span with millisecond-spaced events around window boundaries.
    t0 = 1_700_000_000.0
    year = 365.0 * 86_400.0
    w_trail = 30.0 * 86_400.0
    w_short = 3_600.0
    w_long = 7.0 * 86_400.0

    rows: list[dict[str, object]] = []
    eid = 0
    # Spread 500 distinct high-ID entities across a full year to ensure large key ranges and spans.
    for k in range(500):
        rows.append(
            dict(
                event_id=eid,
                event_time=t0 + (k / 500.0) * year,
                account_id=2_000_000 + k,
                device_id=1_500_000 + k,
                ip_id=3_000_000 + k,
                counterparty_id=4_000_000 + k,
                counterparty_type="merchant",
                amount=25.0,
                observed_label=np.nan,
                label_time=np.nan,
            )
        )
        eid += 1

    # Millisecond-spaced events on high entity IDs near the end of the 1-year span, straddling window boundaries.
    hi_dev = 9_999_999
    hi_acc1 = 8_000_001
    hi_acc2 = 8_000_002
    hi_cp = 7_777_777
    t_base = t0 + year - w_trail - 10.0
    boundary_events = [
        (t_base, hi_acc1, hi_dev, hi_cp),
        (t_base + 0.001, hi_acc2, hi_dev, hi_cp),  # 1 ms later -> must see hi_acc1 on hi_dev & hi_cp
        (t_base + w_short - 0.001, hi_acc1, hi_dev, hi_cp),  # 1 ms inside short window
        (t_base + w_short + 0.001, hi_acc1, hi_dev, hi_cp),  # 1 ms outside first event's short window
        (t_base + w_trail - 0.001, hi_acc2, hi_dev, hi_cp),  # 1 ms inside trailing window for hi_acc1
        (t_base + w_trail + 0.001, hi_acc2, hi_dev, hi_cp),  # 1 ms outside first event's trailing window
    ]
    for ts, acc, dev, cp in boundary_events:
        rows.append(
            dict(
                event_id=eid,
                event_time=ts,
                account_id=acc,
                device_id=dev,
                ip_id=3_999_999,
                counterparty_id=cp,
                counterparty_type="merchant",
                amount=50.0,
                observed_label=np.nan,
                label_time=np.nan,
            )
        )
        eid += 1

    df = pd.DataFrame(rows)
    rep = check_ring_parity(df, trailing_window=w_trail, short_window=w_short, long_window=w_long)
    assert rep.equal, rep.mismatches
    assert rep.max_abs_diff <= 1e-12

    rf = ring_features(df, trailing_window=w_trail, short_window=w_short, long_window=w_long)
    # Row 501 (t_base + 0.001s, hi_acc2) sees hi_acc1 as strictly earlier on hi_dev (1 ms separation preserved).
    assert rf.loc[501, "device_ring_accounts"] == 1.0
    # Row 502 (t_base + w_short - 0.001s, hi_acc1) sees its own t_base event inside short_window.
    assert rf.loc[502, "account_burst_ratio"] == 1.0


def test_ring_shared_attribute_supernode_point_in_time_and_parity():
    # Regression for P1-FK2: strictly point-in-time super-node guard on shared identity attributes (no O(k^2), no leakage).
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    placeholder = hash_attribute("email", "noreply@placeholder.invalid")
    legit_hash = hash_attribute("phone", "+15559999")
    tie_hash = hash_attribute("ssn", "tie_burst")

    attrs: list[EntityAttribute] = []
    # 5 accounts attach at t=10, 20, 30, 40, 50 (<= max_entity_degree=5), 6th at t=100 crosses super-node cap,
    # then 244 more attach at t=101..344 (250 total accounts on the placeholder hash).
    for k in range(5):
        attrs.append(
            EntityAttribute(
                entity_type="account",
                entity_id=k,
                name="email",
                value_hash=placeholder,
                first_seen=base + timedelta(seconds=10 * (k + 1)),
            )
        )
    for k in range(5, 250):
        attrs.append(
            EntityAttribute(
                entity_type="account",
                entity_id=k,
                name="email",
                value_hash=placeholder,
                first_seen=base + timedelta(seconds=100 + (k - 5)),
            )
        )
    # Also test duplicate earlier observation for account 0 (should tighten min first_seen without double-counting).
    attrs.append(
        EntityAttribute(
            entity_type="account",
            entity_id=0,
            name="email",
            value_hash=placeholder,
            first_seen=base + timedelta(seconds=5),
        )
    )
    # Legitimate non-supernode attribute linking accounts 0 and 1 at t=120.
    for aid in (0, 1):
        attrs.append(
            EntityAttribute(
                entity_type="account",
                entity_id=aid,
                name="phone",
                value_hash=legit_hash,
                first_seen=base + timedelta(seconds=120),
            )
        )
    # Tied burst: 6 accounts all attach at exact t=50 -> never <= 5 for any t > 50, so must never contribute peers.
    for aid in range(100, 106):
        attrs.append(
            EntityAttribute(
                entity_type="account",
                entity_id=aid,
                name="ssn",
                value_hash=tie_hash,
                first_seen=base + timedelta(seconds=50),
            )
        )

    probe_times = [
        (25.0, 0),  # {0, 1} attached < 25 -> 1 peer (no future leakage from t>=100 super-node!)
        (55.0, 0),  # {0, 1, 2, 3, 4} attached < 55 (5 <= cap) -> 4 peers
        (100.0, 0),  # acct 5 attaches AT 100 (not < 100), so still 5 <= cap -> 4 peers
        (100.001, 0),  # 6 accounts < 100.001 -> super-node excluded -> 0 peers
        (150.0, 0),  # placeholder still super-node, legit_hash active -> 1 peer (acct 1)
        (400.0, 10),  # only on super-node placeholder -> 0 peers
        (60.0, 100),  # tied 6-account burst at t=50 -> super-node -> 0 peers
    ]
    ev = pd.DataFrame(
        [
            dict(
                event_id=i,
                event_time=base + timedelta(seconds=sec),
                account_id=aid,
                device_id=500 + i,
                ip_id=600 + i,
                counterparty_id=-1,
                counterparty_type="none",
                amount=10.0,
            )
            for i, (sec, aid) in enumerate(probe_times)
        ]
    )

    rf = ring_features(ev, attributes=attrs, max_entity_degree=5)
    np.testing.assert_allclose(rf["ring_shared_attr_degree"].to_numpy(), [1.0, 4.0, 4.0, 0.0, 1.0, 0.0, 0.0])

    rep = check_ring_parity(ev, attributes=attrs, max_entity_degree=5)
    assert rep.equal, rep.mismatches
    assert rep.max_abs_diff <= 1e-12
