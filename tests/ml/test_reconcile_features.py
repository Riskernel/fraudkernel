"""Point-in-time reconciliation features: the arithmetic, the grace period, and the no-peeking guarantee."""

import numpy as np
import pandas as pd
import pytest

from fraudkernel.features.reconcile import reconcile_features

DAY = 86400.0
CUT = 30 * DAY


def _frame(rows):
    """rows: (day, account, event_type, amount)."""
    return pd.DataFrame(
        {
            "event_time": [r[0] * DAY for r in rows],
            "account_id": [r[1] for r in rows],
            "event_type": [r[2] for r in rows],
            "amount": [float(r[3]) for r in rows],
        }
    )


def test_hand_built_example_arithmetic():
    df = _frame([(0, 1, "payment", 100), (1, 1, "payment", 200), (3, 1, "deposit", 100), (10, 1, "payment", 50)])
    f = reconcile_features(df, window_days=30, grace_days=5)
    last = f.iloc[3]
    assert (
        last["booked_due_usd"] == 300.0
    )  # the day 0 and day 1 bookings are at least 5 days old; the booking on day 10 itself is not
    assert last["settled_usd"] == 100.0
    assert last["settle_gap_usd"] == 200.0
    assert last["settle_gap_ratio"] == pytest.approx(2 / 3)
    first = f.iloc[0]
    assert first["booked_due_usd"] == 0.0 and np.isnan(first["settle_gap_ratio"])  # nothing is due yet, so no ratio


def test_deposit_and_other_rows_are_nan():
    df = _frame([(0, 1, "payment", 100), (3, 1, "deposit", 100), (4, 1, "signup", 0)])
    f = reconcile_features(df)
    assert f.iloc[1:].isna().all().all()
    assert f.iloc[0].notna().sum() >= 3


def test_booking_younger_than_grace_is_not_due():
    df = _frame([(0, 1, "payment", 100), (4.99, 1, "payment", 10), (5, 1, "payment", 10)])
    f = reconcile_features(df, grace_days=5)
    assert f["booked_due_usd"].iloc[1] == 0.0  # 4.99 days old: cash may still be on its way
    assert f["booked_due_usd"].iloc[2] == 100.0  # exactly 5 days old: due


def test_window_drops_old_bookings():
    df = _frame([(0, 1, "payment", 100), (40, 1, "payment", 10)])
    f = reconcile_features(df, window_days=30, grace_days=5)
    assert f["booked_due_usd"].iloc[1] == 0.0


def test_entities_do_not_mix_and_missing_entity_is_nan():
    df = _frame(
        [(0, 1, "payment", 100), (0.5, 2, "payment", 70), (6, 1, "payment", 1), (6, 2, "payment", 1), (7, -1, "payment", 5)]
    )
    f = reconcile_features(df, grace_days=5)
    assert f["booked_due_usd"].iloc[2] == 100.0 and f["booked_due_usd"].iloc[3] == 70.0
    assert f.iloc[4].isna().all()


def test_deposit_at_the_same_instant_does_not_change_the_row():
    base = _frame([(0, 1, "payment", 100), (10, 1, "payment", 50)])
    with_dep = pd.concat([base, _frame([(10, 1, "deposit", 100)])], ignore_index=True)
    a = reconcile_features(base).iloc[1]
    b = reconcile_features(with_dep).iloc[1]
    pd.testing.assert_series_equal(a, b)
    assert b["settled_usd"] == 0.0


def test_bad_grace_is_rejected():
    with pytest.raises(ValueError):
        reconcile_features(_frame([(0, 1, "payment", 1)]), window_days=5, grace_days=5)


def _world(seed: int = 0, n: int = 4000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 60 * DAY, n))
    return pd.DataFrame(
        {
            "event_time": t,
            "account_id": rng.integers(0, 25, n),
            "event_type": rng.choice(["payment", "deposit", "signup"], n, p=[0.5, 0.4, 0.1]),
            "amount": np.round(rng.lognormal(5, 1, n), 2),
        }
    )


def _scramble_future(df: pd.DataFrame, cut: float, seed: int = 1) -> pd.DataFrame:
    """Rewrite every event after `cut`: new times, accounts, kinds and amounts."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    f = out["event_time"] > cut
    k = int(f.sum())
    out.loc[f, "event_time"] = cut + 1 + rng.uniform(0, 40 * DAY, k)
    out.loc[f, "account_id"] = rng.integers(0, 25, k)
    out.loc[f, "event_type"] = rng.choice(["payment", "deposit"], k)
    out.loc[f, "amount"] = rng.uniform(1, 99999, k)
    return out


def test_future_rewrite_does_not_move_past_features():
    df = _world()
    past = (df["event_time"] <= CUT).to_numpy()
    assert past.sum() > 1000 and (~past).sum() > 1000
    a = reconcile_features(df)
    b = reconcile_features(_scramble_future(df, CUT))
    pd.testing.assert_frame_equal(a[past], b[past], rtol=1e-9, atol=1e-6)


def test_guard_is_not_vacuous_the_future_rows_do_change():
    df = _world()
    late = (df["event_time"] > CUT).to_numpy()
    a = reconcile_features(df)
    b = reconcile_features(_scramble_future(df, CUT))
    assert not np.allclose(a[late].fillna(-1).to_numpy(), b[late].fillna(-1).to_numpy())


def test_row_order_does_not_matter():
    df = _world(2, 1500)
    shuffled = df.sample(frac=1.0, random_state=3)
    a = reconcile_features(df)
    b = reconcile_features(shuffled).loc[df.index]
    pd.testing.assert_frame_equal(a, b, rtol=1e-9, atol=1e-6)


def test_matches_slow_reference():
    df = _world(4, 800)
    f = reconcile_features(df, window_days=30, grace_days=5)
    t, acc, kind, amt = (df[c].to_numpy() for c in ("event_time", "account_id", "event_type", "amount"))
    for i in range(0, 800, 37):
        if kind[i] != "payment":
            assert f.iloc[i].isna().all()
            continue
        same = acc == acc[i]
        due = amt[same & (kind == "payment") & (t >= t[i] - 30 * DAY) & (t <= t[i] - 5 * DAY)].sum()
        dep = amt[same & (kind == "deposit") & (t >= t[i] - 30 * DAY) & (t < t[i])].sum()
        assert f["booked_due_usd"].iloc[i] == pytest.approx(due)
        assert f["settled_usd"].iloc[i] == pytest.approx(dep)
