import numpy as np
import pandas as pd
import pytest
from toy import DAY, toy_world

from fraudkernel.features import build_features

CUT = 15 * DAY


def _scramble_future(df: pd.DataFrame, cut: float, seed: int = 1) -> pd.DataFrame:
    """Rewrite every event after ``cut``: new accounts/devices, amounts, labels, times."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    f = out["event_time"] > cut
    k = int(f.sum())
    out.loc[f, "event_time"] = cut + 1 + np.sort(rng.uniform(0, 20 * DAY, k))
    out.loc[f, "account_id"] = rng.integers(0, 50, k)
    out.loc[f, "device_id"] = rng.integers(0, 50, k)
    out.loc[f, "amount"] = rng.uniform(1, 9999, k)
    out.loc[f, "observed_label"] = rng.choice([0.0, 1.0, np.nan], k)
    out.loc[f, "label_time"] = out.loc[f, "event_time"] + rng.uniform(0, 5 * DAY, k)
    out.loc[f, "is_fraud"] = rng.random(k) < 0.5
    # pre-cut events keep their rows but their labels may now arrive at different times *after* cut
    late = (~f) & (out["label_time"] > cut)
    out.loc[late, "label_time"] = cut + rng.uniform(1, 9 * DAY, int(late.sum()))
    return out


def test_future_rewrite_does_not_move_past_features():
    df = toy_world()
    past = (df["event_time"] <= CUT).to_numpy()
    assert past.sum() > 1000 and (~past).sum() > 1000
    a = build_features(df)
    b = build_features(_scramble_future(df, CUT))
    assert _prefix_stable(a, b, past)


def test_row_order_does_not_matter():
    df = toy_world(2000)
    shuffled = df.sample(frac=1.0, random_state=3)
    a = build_features(df)
    b = build_features(shuffled).loc[df.index]
    pd.testing.assert_frame_equal(a, b, rtol=1e-9)


def _prefix_stable(a: pd.DataFrame, b: pd.DataFrame, past) -> bool:
    """True when features for ``past`` rows agree (float summation noise ~1e-12 is not leakage)."""
    try:
        pd.testing.assert_frame_equal(a[past], b[past], rtol=1e-9, atol=1e-9)
    except AssertionError:
        return False
    return True


def test_guard_is_not_vacuous_a_leaky_feature_is_caught_by_the_same_check():
    """Negative control: a feature that reads the whole account history (future included)
    must FAIL the identical future-rewrite comparison, otherwise the check proves nothing."""
    df = toy_world()
    scrambled = _scramble_future(df, CUT)
    past = (df["event_time"] <= CUT).to_numpy()

    def leaky(d: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"acct_mean_all_time": d.groupby("account_id")["amount"].transform("mean")})

    assert not _prefix_stable(leaky(df), leaky(scrambled), past)
    assert _prefix_stable(build_features(df), build_features(df.copy()), past)


def test_matches_slow_reference_on_counts_and_amounts():
    df = toy_world(800, seed=4)
    X = build_features(df, entities=["account_id"], pair_features=False)
    t = df["event_time"].to_numpy()
    for i in (0, 5, 100, 400, 799):
        m = (df["account_id"].to_numpy() == df["account_id"].iat[i]) & (t < t[i])
        w = m & (t >= t[i] - 3600)
        assert X["account_id_n_prior"].iat[i] == (m & (t >= t[i] - 30 * 86400.0)).sum()
        assert X["account_id_cnt_1h"].iat[i] == w.sum()
        assert X["account_id_amt_1h"].iat[i] == pytest.approx(df["amount"].to_numpy()[w].sum())


def test_known_fraud_counts_only_labels_that_arrived():
    df = toy_world(2000, seed=5)
    X = build_features(df, entities=["account_id"], pair_features=False)
    i = int(np.argmax(X["account_id_known_fraud"].to_numpy()))
    a, t = df["account_id"].iat[i], df["event_time"].iat[i]
    m = (df["account_id"] == a) & (df["observed_label"] == 1) & (df["label_time"] < t)
    assert X["account_id_known_fraud"].iat[i] == m.sum() > 0


def test_distinct_counts_devices_per_account_so_far():
    df = pd.DataFrame(
        {
            "event_time": [1.0, 2.0, 3.0, 4.0],
            "amount": [1.0] * 4,
            "account_id": [1, 1, 1, 1],
            "device_id": [7, 8, 7, 9],
        }
    )
    X = build_features(df)
    assert X["account_id_distinct_device_id"].tolist() == [0, 1, 2, 2]


def test_empty_and_missing_inputs():
    with pytest.raises(ValueError):
        build_features(toy_world(10).iloc[:0])
    df = toy_world(300)
    df.loc[df.index[:5], "account_id"] = np.nan
    X = build_features(df)
    assert X["account_id_cnt_1h"].iloc[:5].isna().all()
    assert X["account_id_cnt_1h"].iloc[5:].notna().all()
    bad = toy_world(50)
    bad.loc[3, "event_time"] = np.nan
    with pytest.raises(ValueError):
        build_features(bad)


def test_datetime_time_column():
    df = toy_world(500)
    a = build_features(df)
    d2 = df.copy()
    d2["event_time"] = pd.to_datetime(d2["event_time"], unit="s")
    d2["label_time"] = pd.to_datetime(d2["label_time"], unit="s")
    b = build_features(d2)
    pd.testing.assert_frame_equal(a, b, rtol=1e-6)


def test_ground_truth_case_id_is_never_a_feature():
    df = toy_world(2000)
    df["case_id"] = np.where(df["is_fraud"], np.arange(len(df)) % 7, -1)
    out = build_features(df)
    assert not [c for c in out.columns if c.startswith("case_id")]


def test_negative_sentinel_ids_are_missing_not_a_global_entity():
    """-1 means "no referrer": it must not become one giant entity with global rolling stats."""
    import numpy as np
    import pandas as pd

    from fraudkernel.features import build_features

    n = 50
    df = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "event_time": pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n), unit="h"),
            "account_id": np.arange(n) % 5,
            "referrer_id": -1,
            "amount": 10.0,
        }
    )
    X = build_features(df)
    assert X["referrer_id_n_prior"].isna().all()


def _brute_trailing(df: pd.DataFrame, e: str, o: str, window: float):
    """Slow reference: events and distinct partners of the same entity in [t - window, t)."""
    t = df["event_time"].to_numpy()
    n, d = [], []
    for i in range(len(df)):
        m = (df[e].to_numpy() == df[e].iat[i]) & (t < t[i]) & (t >= t[i] - window)
        n.append(m.sum())
        d.append(df.loc[m, o].nunique())
    return np.array(n, dtype="float64"), np.array(d, dtype="float64")


def test_trailing_30_day_n_prior_and_distinct_match_a_slow_reference():
    """Both cumulative families are 30-day trailing counts, equal to a row-by-row reference on a random table."""
    rng = np.random.default_rng(11)
    n = 600
    df = pd.DataFrame(
        {
            "event_time": np.sort(rng.uniform(0, 90 * 86400.0, n)),
            "amount": 1.0,
            "account_id": rng.integers(0, 8, n),
            "device_id": rng.integers(0, 12, n),
        }
    )
    X = build_features(df, entities=["account_id", "device_id"])
    nref, dref = _brute_trailing(df, "account_id", "device_id", 30 * 86400.0)
    assert X["account_id_n_prior"].to_numpy().tolist() == nref.tolist()
    assert X["account_id_distinct_device_id"].to_numpy().tolist() == dref.tolist()
    assert max(dref) >= 2 and dref.min() == 0


def test_trailing_window_edges_are_inclusive_below_and_strict_above():
    """An event exactly 30 days earlier still counts; one a second older does not; one at the same time does not."""
    day = 86400.0
    t = [0.0, 1.0, 30 * day, 30 * day + 1.0, 60 * day + 1.0, 60 * day + 1.0]
    df = pd.DataFrame(
        {
            "event_time": t,
            "amount": 1.0,
            "account_id": [1] * 6,
            "device_id": [10, 11, 12, 13, 14, 15],
        }
    )
    X = build_features(df, entities=["account_id", "device_id"])
    # row 2 (t = 30d): window [0, 30d) holds t=0 and t=1.  row 3 (30d+1): [1, 30d+1) holds 1 and 30d, t=0 just fell off.
    # row 4 (60d+1): [30d+1, 60d+1) holds only 30d+1.  row 5 shares row 4's time, so it never sees row 4.
    assert X["account_id_n_prior"].tolist() == [0.0, 1.0, 2.0, 2.0, 1.0, 1.0]
    assert X["account_id_distinct_device_id"].tolist() == [0.0, 1.0, 2.0, 2.0, 1.0, 1.0]
    # a repeat of the same partner inside the window is one distinct partner, not two
    df2 = df.assign(device_id=[10, 10, 10, 10, 10, 10])
    X2 = build_features(df2, entities=["account_id", "device_id"])
    assert X2["account_id_distinct_device_id"].tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    # a partner seen at t=0 and again at 25 days is still in the window at 40 days
    df3 = pd.DataFrame({"event_time": [0.0, 25 * day, 40 * day], "amount": 1.0, "account_id": 1, "device_id": [7, 7, 8]})
    X3 = build_features(df3, entities=["account_id", "device_id"])
    assert X3["account_id_distinct_device_id"].tolist() == [0.0, 1.0, 1.0]
