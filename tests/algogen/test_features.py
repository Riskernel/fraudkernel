from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.algogen import (
    FeatureSpec,
    LLMClient,
    RuleError,
    check_point_in_time,
    compile_feature,
    grid_feature_proposer,
    llm_feature_proposer,
    parse_spec,
    run_feature_guard,
    scripted_bad_feature_proposer,
)
from fraudkernel.algogen.features import WINDOWS, feature_prompt
from fraudkernel.features import build_features

ENT = ["account_id", "device_id", "ip_id"]


def tiny() -> pd.DataFrame:
    t = pd.to_datetime("2025-01-01") + pd.to_timedelta([0, 600, 1200, 4000, 4000, 90000], unit="s")
    return pd.DataFrame({
        "event_time": t, "account_id": [1, 1, 1, 1, 2, 1], "device_id": [7, 7, 8, 8, 8, 7], "ip_id": [1, 1, 1, 1, 1, 1],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "geo_km": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "session_sec": [9.0] * 6, "is_fraud": [0, 0, 0, 1, 0, 1], "observed_label": [0, 0, 0, 1, 0, 1],
        "label_time": pd.to_datetime("2025-01-02") + pd.to_timedelta([0] * 6, unit="s"),
    })  # fmt: skip


# ---------------------------------------------------------------- compile against hand-computed values
def test_count_sum_mean_ratio_since_prev_distinct_on_a_tiny_table():
    df = tiny()
    c = lambda **k: compile_feature(FeatureSpec("f", **k), df)  # noqa: E731
    assert c(entity="account_id", agg="count", window="1h").tolist()[:4] == [
        0,
        1,
        2,
        2,
    ]  # row 3 at 4000 s sees 600 and 1200; the event at 0 is outside one hour
    assert c(entity="account_id", agg="count", window="all").tolist() == [0, 1, 2, 3, 0, 4]
    assert c(entity="account_id", agg="count", window="1h")[5] == 0  # a day later: window empty
    s = c(entity="account_id", agg="sum", window="all", over="amount")
    assert s[3] == 60.0 and s[5] == 100.0  # strictly earlier events of account 1 only
    m = c(entity="account_id", agg="mean", window="all", over="geo_km")
    assert np.isnan(m[0]) and m[2] == 1.5
    r = c(entity="account_id", agg="ratio", window="all")
    assert r[1] == pytest.approx(20.0 / 10.0) and r[3] == pytest.approx(40.0 / 20.0)
    sp = c(entity="account_id", agg="since_prev")
    assert np.isnan(sp[0]) and sp[1] == 600 and sp[5] == 90000 - 4000
    d = c(entity="device_id", agg="distinct", over="account_id")
    assert d.tolist() == [0, 1, 0, 1, 1, 1]  # distinct accounts seen with the device strictly before; same-time pairs excluded


def test_ties_do_not_see_each_other():
    df = tiny()  # rows 3 and 4 share a timestamp and device
    v = compile_feature(FeatureSpec("f", "device_id", "count", "all"), df)
    assert v[3] == 1 and v[4] == 1  # row 2 only; neither sees the other


# ---------------------------------------------------------------- grammar
@pytest.mark.parametrize(
    "bad,category",
    [
        ("x", "grammar"),
        ({"entity": "account_id", "agg": "count", "bogus": 1}, "grammar"),
        ({"entity": "nope", "agg": "count"}, "grammar"),
        ({"entity": "account_id", "agg": "median"}, "grammar"),
        ({"entity": "account_id", "agg": "count", "window": "next_7d"}, "grammar"),
        ({"entity": "account_id", "agg": "distinct", "over": "device_id", "window": "1h"}, "grammar"),
        ({"entity": "account_id", "agg": "since_prev", "window": "24h"}, "grammar"),
        ({"entity": "account_id", "agg": "sum", "over": "device_id"}, "grammar"),
        ({"entity": "account_id", "agg": "sum"}, "grammar"),
        ({"entity": "account_id", "agg": "distinct", "over": "account_id"}, "grammar"),
        ({"entity": "account_id", "agg": "count", "over": "amount"}, "grammar"),
        ({"entity": "account_id", "agg": "mean", "window": "all", "over": "is_fraud"}, "forbidden"),
        ({"entity": "case_id", "agg": "count"}, "forbidden"),
        ({"entity": "account_id", "agg": "mean", "over": "label_time"}, "forbidden"),
    ],
)
def test_parse_spec_rejects(bad, category):
    with pytest.raises(RuleError) as e:
        parse_spec(bad, ENT)
    assert e.value.category == category


def test_parse_spec_accepts_and_names():
    s = parse_spec({"entity": "device_id", "agg": "mean", "window": "7d", "over": "geo_km", "name": "geo per device"}, ENT)
    assert s == FeatureSpec("geo_per_device", "device_id", "mean", "7d", "geo_km")
    assert set(WINDOWS) >= {"1h", "all"}


# ---------------------------------------------------------------- the point-in-time proof
ALL_SPECS = [
    FeatureSpec("a", "account_id", "count", "24h"),
    FeatureSpec("b", "device_id", "sum", "7d", "amount"),
    FeatureSpec("c", "ip_id", "mean", "30d", "session_sec"),
    FeatureSpec("d", "account_id", "ratio", "6h"),
    FeatureSpec("e", "device_id", "distinct", "all", "account_id"),
    FeatureSpec("f", "account_id", "since_prev", "all"),
]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.agg)
def test_every_aggregation_passes_the_proof(small, spec):
    chk = check_point_in_time(spec, small)
    assert chk.ok, chk.reason


def future_reader(spec, df):
    """A deliberately leaky compiler: counts the entity's events in a window centred on now (reads the future)."""
    t = df["event_time"].astype("int64").to_numpy() / 1e9
    code = pd.factorize(df[spec.entity])[0]
    out = np.zeros(len(df))
    for c in np.unique(code):
        idx = np.flatnonzero(code == c)
        tt = t[idx]
        out[idx] = [(np.abs(tt - x) <= 3600).sum() - 1 for x in tt]
    return out


def label_reader(spec, df):
    """A deliberately leaky compiler: the entity's share of fraud labels (reads labels)."""
    return df.groupby(spec.entity)["is_fraud"].transform("mean").to_numpy("float64")


def amount_of_next_event(spec, df):
    """Leaks the next event's amount for the same entity."""
    d = df.sort_values("event_time", kind="stable")
    nxt = d.groupby(spec.entity)["amount"].shift(-1)
    return nxt.reindex(df.index).to_numpy("float64")


def test_proof_catches_a_compiler_that_reads_the_future(frame):
    chk = check_point_in_time(FeatureSpec("x", "device_id", "count", "1h"), frame.iloc[:20_000], compile_fn=future_reader)
    assert not chk.ok and "future" in chk.reason


def test_proof_catches_a_compiler_that_reads_labels(small):
    chk = check_point_in_time(ALL_SPECS[0], small, compile_fn=label_reader)
    assert not chk.ok and "label" in chk.reason or "future" in chk.reason


def test_proof_catches_next_event_peeking(small):
    chk = check_point_in_time(ALL_SPECS[0], small, compile_fn=amount_of_next_event)
    assert not chk.ok


# ---------------------------------------------------------------- the guard end to end
def test_guard_handles_leaks_malformed_and_duplicates(frame):
    rep = run_feature_guard(frame.iloc[:30_000], {"bad": scripted_bad_feature_proposer}, n_boot=30)
    st = rep.table.set_index("name").status
    assert st["leak: label mean"] == "rejected_forbidden" and st["leak: case entity"] == "rejected_forbidden"
    assert st["leak: future window"] == "rejected_grammar" and st["malformed"] == "rejected_grammar"
    assert st["duplicate_of_built-in"] == "no_lift" and rep.kept["bad"] == []
    assert rep.summary().loc["bad", "kept"] == 0


def test_guard_with_the_shipped_cassette_is_deterministic():
    from fraudkernel.algogen.demo import CASSETTES, demo_frame

    df = demo_frame().iloc[:30_000]
    prop = {"llm": llm_feature_proposer(LLMClient.replay(CASSETTES["r2"])), "grid": grid_feature_proposer}
    a = run_feature_guard(df, prop, n_boot=20)
    b = run_feature_guard(df, prop, n_boot=20)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert (a.table.loc[a.table.status == "kept", "lift_low"] > 0).all()  # kept implies an interval above zero


def test_guard_failing_proposer_and_bad_window(small):
    def boom(_c):
        raise RuntimeError("down")

    rep = run_feature_guard(small, {"boom": boom, "none": lambda c: []}, n_boot=10)
    assert rep.table.status.tolist() == ["rejected_grammar"]
    with pytest.raises(ValueError, match="maturity"):
        run_feature_guard(small, {}, maturity_days=10_000)


def test_prompt_lists_grammar_and_existing_features(small):
    seen = {}

    def spy(ctx):
        seen["p"] = feature_prompt(ctx)
        return []

    run_feature_guard(small, {"s": spy}, n_boot=5)
    assert "since_prev" in seen["p"] and "account_id" in seen["p"] and "strictly earlier" in seen["p"]


def test_weighted_average_precision_matches_sklearn_without_ties_and_bootstrap_is_seeded():
    from sklearn.metrics import average_precision_score

    from fraudkernel.algogen.features import _paired_bootstrap_ci, _weighted_ap

    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(float)
    s = rng.random(500) + y * 0.3
    order = np.argsort(-s, kind="stable")
    assert _weighted_ap(order, y, np.ones(500)) == pytest.approx(average_precision_score(y, s))
    assert _weighted_ap(order, np.zeros(500), np.ones(500)) == 0.0  # no positives: defined as zero, not a crash
    better = rng.random(500) + y * 1.5
    lo, hi = _paired_bootstrap_ci(y, better, s, 0.95, 100, 0)
    assert 0 < lo < hi  # a clearly better scorer has an interval above zero
    assert (lo, hi) == _paired_bootstrap_ci(y, better, s, 0.95, 100, 0)
    lo0, hi0 = _paired_bootstrap_ci(y, s, s, 0.95, 50, 0)
    assert lo0 == hi0 == 0.0  # identical scores: no lift, ever


# ---------------------------------------------------------------- R2 positive control and clustered bootstrap
def test_day_grouped_bootstrap_is_wider_than_the_event_bootstrap_when_fraud_is_bursty():
    from fraudkernel.algogen.features import _paired_bootstrap_ci

    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(30), 100)
    burst = np.repeat(rng.random(30) < 0.3, 100)  # fraud arrives on a few whole days
    y = (burst & (rng.random(days.size) < 0.4)).astype(float)
    base = rng.random(days.size)
    new = base + y * 0.35 * (days % 2 == 0)  # the new model helps only on even days
    ev = _paired_bootstrap_ci(y, new, base, 0.9, 400, 0)
    gr = _paired_bootstrap_ci(y, new, base, 0.9, 400, 0, days)
    assert (gr[1] - gr[0]) > 1.3 * (ev[1] - ev[0])
    # several model seeds are accepted and stay deterministic
    multi = _paired_bootstrap_ci(y, [new, new], [base, base], 0.9, 100, 0, days)
    assert multi == _paired_bootstrap_ci(y, [new, new], [base, base], 0.9, 100, 0, days)


def test_guard_says_yes_in_a_world_where_the_baseline_lacks_a_useful_family():
    """The notebook's R2 positive control: unchanged guard, `promo_abuse`, grid search proposes geo_km aggregates.

    The built-in baseline has no feature built from ``geo_km`` and fraud sits far from home in this world, so the
    right answer is "keep". An earlier control removed the rolling-count families from the card-testing baseline;
    grid search ranks the whole grammar by univariate average precision and proposed geo_km aggregates, not the
    removed families, so that control kept 0 of 6 and did not test what it claimed.
    """
    df = fraudkernel.make("promo_abuse", seed=0, n_events=60_000)
    assert not any("geo_km" in c for c in build_features(df).columns)
    ctrl = run_feature_guard(df, {"grid": grid_feature_proposer})
    kept = ctrl.table[ctrl.table.status == "kept"]
    assert len(kept) >= 1 and (kept.lift_low > 0).all()  # positive control: the guard says yes
    assert kept.spec.str.contains("geo_km").all()


def test_drop_from_baseline_accepts_names_and_defaults_to_dropping_nothing(small):
    a = run_feature_guard(small, {"n": lambda c: []}, n_boot=5, model_seeds=1)
    b = run_feature_guard(small, {"n": lambda c: []}, n_boot=5, model_seeds=1, drop_from_baseline=["amount"])
    assert np.isfinite(b.base_ap)
    c = run_feature_guard(small, {"n": lambda c: []}, n_boot=5, model_seeds=1, drop_from_baseline=[])
    assert a.base_ap == c.base_ap
