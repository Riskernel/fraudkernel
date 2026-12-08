"""Tests for synthetic adversarial evasion transforms and evasion_stress_test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.bench import ATTACK_NAMES, StressReport, apply_evasion_transform, evasion_stress_test
from fraudkernel.detectors import get
from fraudkernel.features.schema import to_seconds


def test_apply_evasion_transforms_preserve_legit_and_are_deterministic():
    df = fraudkernel.make("cnp_card_testing", seed=0, n_events=4_000)
    cutoff = float(np.quantile(to_seconds(df["event_time"]), 0.6))
    t = to_seconds(df["event_time"])
    legit_orig = df.loc[df["is_fraud"] == 0].reset_index(drop=True)

    for attack in ATTACK_NAMES:
        out1 = apply_evasion_transform(df, attack, seed=42, cutoff=cutoff)
        out2 = apply_evasion_transform(df, attack, seed=42, cutoff=cutoff)
        pd_eq = out1.equals(out2)
        assert pd_eq, attack
        assert len(out1) == len(df)
        # Legitimate rows are untouched (modulo sort order on velocity_pacing).
        legit_new = out1.loc[out1["is_fraud"] == 0].sort_values("event_id").reset_index(drop=True)
        legit_ref = legit_orig.sort_values("event_id").reset_index(drop=True)
        assert legit_new["amount"].equals(legit_ref["amount"])
        assert legit_new["device_id"].equals(legit_ref["device_id"])

    # Entity rotation creates fresh post-cutoff fraud device/ip IDs.
    rot = apply_evasion_transform(df, "entity_rotation", seed=1, cutoff=cutoff)
    post_fraud = (rot["is_fraud"] == 1) & (t >= cutoff)
    assert post_fraud.any()
    assert rot.loc[post_fraud, "device_id"].min() > df["device_id"].max()

    # Label delay shock increases pre-cutoff fraud label lag.
    shock = apply_evasion_transform(df, "label_delay_shock", seed=1, cutoff=cutoff)
    pre_f = (df["is_fraud"] == 1) & (t < cutoff) & df["label_time"].notna()
    assert pre_f.any()
    orig_lag = to_seconds(df.loc[pre_f, "label_time"]) - t[pre_f]
    new_lag = to_seconds(shock.loc[pre_f, "label_time"]) - t[pre_f]
    assert np.all(new_lag >= orig_lag - 1e-6) and new_lag.mean() > 2.5 * orig_lag.mean()


def test_evasion_stress_test_by_name_and_detector_instance():
    rep = evasion_stress_test(
        "hand_rules",
        "cnp_card_testing",
        seed=0,
        n_events=4_000,
        attacks=("smurfing_split", "entity_rotation", "label_delay_shock"),
    )
    assert isinstance(rep, StressReport)
    assert rep.detector == "hand_rules" and rep.scenario == "cnp_card_testing"
    assert len(rep.rows) == 3
    frame = rep.to_frame()
    assert list(frame["attack"]) == ["smurfing_split", "entity_rotation", "label_delay_shock"]
    d = rep.to_dict()
    assert d["detector"] == "hand_rules" and len(d["rows"]) == 3
    assert np.isfinite(rep.worst_drop)

    # Also works with a BaseDetector instance and an explicit DataFrame (deterministic).
    events = fraudkernel.make("ato_payout_change", seed=1, n_events=3_000)
    r1 = evasion_stress_test(
        get("gradient_boosting", seed=0, n_estimators=20), events, seed=1, attacks=("amount_mimicry", "velocity_pacing")
    )
    r2 = evasion_stress_test(
        get("gradient_boosting", seed=0, n_estimators=20), events, seed=1, attacks=("amount_mimicry", "velocity_pacing")
    )
    assert r1.to_dict() == r2.to_dict()


def test_evasion_stress_validation_errors():
    df = fraudkernel.make("cnp_card_testing", seed=0, n_events=2_000)
    with pytest.raises(ValueError, match="unknown attack"):
        apply_evasion_transform(df, "bogus_attack")
    with pytest.raises(ValueError, match="unknown attack"):
        evasion_stress_test("hand_rules", df, attacks=("bogus_attack",))
    with pytest.raises(ValueError, match="budget"):
        evasion_stress_test("hand_rules", df, budget=0.0)

    # Empty DataFrame returns empty copy cleanly.
    assert len(apply_evasion_transform(df.iloc[:0], "smurfing_split")) == 0

    # Numeric timestamps (float seconds) work for velocity_pacing and label_delay_shock.
    df_num = df.copy()
    df_num["event_time"] = to_seconds(df_num["event_time"])
    not_na = df_num["label_time"].notna().to_numpy()
    lt_num = np.where(not_na, to_seconds(df_num["label_time"]), np.nan)
    df_num["label_time"] = lt_num
    df_num = df_num.drop(columns=["case_id"])
    assert len(apply_evasion_transform(df_num, "velocity_pacing", seed=0)) == len(df_num)
    assert len(apply_evasion_transform(df_num, "label_delay_shock", seed=0)) == len(df_num)

    # Custom unregistered non-feature BaseDetector exercises clone + req.features=False path.
    from fraudkernel.detectors import BaseDetector, ScoreView, TrainView
    from fraudkernel.schema import Requirements

    class _AmountOnlyDetector(BaseDetector):
        name = "custom_amt_only"
        paradigm = "rules"
        requires = Requirements(features=False, labels=False)

        def fit(self, train: TrainView) -> _AmountOnlyDetector:
            return self

        def score(self, batch: ScoreView) -> np.ndarray:
            return batch.events["amount"].to_numpy("float64")

    rep = evasion_stress_test(_AmountOnlyDetector(), df, seed=0, attacks=("amount_mimicry", "label_delay_shock"))
    assert rep.detector == "custom_amt_only" and len(rep.rows) == 2


def test_to_seconds_and_stress_transforms_tz_aware_datetimes():
    # Regression for P1-FK5: tz-aware datetime64[ns, tz] Series in to_seconds() and stress transforms.
    naive = pd.Series([pd.Timestamp("2026-01-01 05:00:00"), pd.NaT, pd.Timestamp("2026-01-02 05:00:00")])
    utc = naive.dt.tz_localize("UTC")
    ny = utc.dt.tz_convert("America/New_York")

    s_naive = to_seconds(naive)
    s_utc = to_seconds(utc)
    s_ny = to_seconds(ny)
    assert np.isnan(s_naive[1]) and np.isnan(s_utc[1]) and np.isnan(s_ny[1])
    np.testing.assert_allclose(s_utc[[0, 2]], s_naive[[0, 2]])
    np.testing.assert_allclose(s_ny[[0, 2]], s_utc[[0, 2]])

    df = fraudkernel.make("cnp_card_testing", seed=0, n_events=2_500)
    for tz in ("UTC", "America/New_York"):
        df_tz = df.copy()
        df_tz["event_time"] = df_tz["event_time"].dt.tz_localize("UTC").dt.tz_convert(tz)
        df_tz["label_time"] = df_tz["label_time"].dt.tz_localize("UTC").dt.tz_convert(tz)
        cutoff = float(np.quantile(to_seconds(df_tz["event_time"]), 0.6))

        paced = apply_evasion_transform(df_tz, "velocity_pacing", seed=0, cutoff=cutoff)
        assert isinstance(paced["event_time"].dtype, pd.DatetimeTZDtype)
        assert str(paced["event_time"].dt.tz) == tz
        assert len(paced) == len(df_tz)

        shocked = apply_evasion_transform(df_tz, "label_delay_shock", seed=0, cutoff=cutoff)
        assert isinstance(shocked["label_time"].dtype, pd.DatetimeTZDtype)
        assert str(shocked["label_time"].dt.tz) == tz
        assert shocked["label_time"].isna().equals(df_tz["label_time"].isna())

    df_utc = df.copy()
    df_utc["event_time"] = df_utc["event_time"].dt.tz_localize("UTC")
    df_utc["label_time"] = df_utc["label_time"].dt.tz_localize("UTC")
    rep = evasion_stress_test("hand_rules", df_utc, seed=0, attacks=("velocity_pacing", "label_delay_shock"))
    assert len(rep.rows) == 2 and np.isfinite(rep.worst_drop)
