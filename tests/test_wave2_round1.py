"""Regression tests for the wave 2 persona-review round 1 fixes (each fails on the pre-fix code)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import fraudkernel as fk
from fraudkernel import bench
from fraudkernel.audit import AuditInputError, AuditOptions, Columns, make_provenance, prepare, render_report, run_audit
from fraudkernel.columns import FEATURE_COLUMNS, TRUTH_COLUMNS
from fraudkernel.eval import (
    bootstrap_ci,
    case_recall,
    compare_protocols,
    cost_optimal_threshold,
    dollars_prevented_before_exit,
    honest_split,
    same_test_splits,
    time_to_first_alert,
)
from fraudkernel.eval import metrics as M
from fraudkernel.eval.splits import PROTOCOLS
from fraudkernel.features import build_features

N = 20_000


@pytest.fixture(scope="module")
def worlds():
    return {s: fk.make(s, seed=0, n_events=N) for s in fk.list_scenarios()}


# ---- D3: ids carry no label; roles
def test_no_entity_id_range_separates_fraud_from_legit(worlds):
    for sc, df in worlds.items():
        for c in ("account_id", "device_id", "ip_id", "counterparty_id", "referrer_id"):
            live = df[df[c] >= 0]
            if live.is_fraud.nunique() < 2:
                continue
            a = roc_auc_score(live.is_fraud, live[c].astype(float))
            assert 0.25 < a < 0.75, (sc, c, a)


def test_permutation_keeps_equalities_and_minus_one():
    from fraudkernel.sim.core import _permute_ids

    d = {
        "account": np.array([0, 1, 2, 1]), "device": np.array([9, 9, 5, 0]), "ip": np.array([3, -1, 3, 4]),
        "cp": np.array([2, 0, -1, 2]), "ref": np.array([-1, -1, 1, -1]),
    }  # fmt: skip
    before = {k: v.copy() for k, v in d.items()}
    _permute_ids(d, 0)
    assert (d["cp"][[0, 3]] == d["account"][2]).all() and d["cp"][1] == d["account"][0]  # cp pointed at accounts 2 and 0
    assert d["ref"][2] == d["account"][1]
    assert (d["ip"] == -1).sum() == 1 and d["cp"][2] == -1
    assert d["device"][0] == d["device"][1]
    assert not all(np.array_equal(d[k], before[k]) for k in d)
    e = {k: v.copy() for k, v in before.items()}
    _permute_ids(e, 0)
    assert all(np.array_equal(d[k], e[k]) for k in d)  # seeded


# measured AUC at the test world's seed 0 (scripts/guard in handoff log) plus 0.03 headroom; ceilings per scenario
GUARD_MEASURED = {
    "cnp_card_testing": 0.8184, "app_scam_mules": 0.7569, "ato_payout_change": 0.835,
    "promo_abuse": 0.9047, "credit_bust_out": 0.8949, "refund_abuse": 0.9322,
}  # fmt: skip


def test_shallow_model_on_raw_columns_stays_below_ceiling(worlds):
    """Multivariate realism guard: a depth-3 tree on raw observable columns only (no ids) must not near-perfectly separate."""
    for sc, df in worlds.items():
        X = build_features(df, include_raw=True)[
            ["amount", "geo_km", "session_sec", "category", "legacy_score", "event_type_code"]
        ]
        cut = int(len(df) * 0.6)
        m = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X.iloc[:cut].fillna(-1), df.is_fraud.iloc[:cut])
        auc = roc_auc_score(df.is_fraud.iloc[cut:], m.predict_proba(X.iloc[cut:].fillna(-1))[:, 1])
        assert auc < GUARD_MEASURED.get(sc, 0.955) + 0.03, (sc, auc)


def test_roles_and_observable_view(tmp_path):
    df = fk.make("cnp_card_testing", n_events=2000, view="observable")
    assert not set(TRUTH_COLUMNS) & set(df.columns)
    assert set(FEATURE_COLUMNS) <= set(df.columns)
    full = fk.make("cnp_card_testing", n_events=2000)
    from fraudkernel.sim import export

    paths = export(full, tmp_path, formats=("parquet",))
    card = json.loads(paths[-1].read_text())
    assert set(card["roles"]["truth"]) == set(TRUTH_COLUMNS)
    assert "loss_usd" in card["roles"]["truth"] and "loss_usd" not in card["roles"]["feature"]
    with pytest.raises(ValueError):
        fk.make("cnp_card_testing", n_events=2000, view="nope")


# ---- D1/D5: same-test protocols, immature option
def test_protocols_share_test_rows_and_naive_mixes_the_future(worlds):
    df = worlds["cnp_card_testing"]
    sp = same_test_splits(df)
    assert set(sp) == set(PROTOCOLS)
    base = sp["honest_time"].test_idx
    assert all(np.array_equal(s.test_idx, base) for s in sp.values())
    n_train = len(sp["honest_time"].train_idx)
    assert len(sp["matured_labels"].train_idx) == len(sp["oracle"].train_idx) == n_train == len(sp["naive_random"].train_idx)
    t = df.event_time.to_numpy()
    cutoff = sp["honest_time"].cutoff
    nv = sp["naive_random"].train_idx
    assert not set(nv) & set(base)
    assert (df.event_time.iloc[nv].astype("int64") / 1e9 >= cutoff).any(), "naive training must include final-period rows"
    assert (t[sp["honest_time"].train_idx] < t[base].min()).all()
    # same past rows, different labels: matured has at least as many positives as honest
    assert sp["matured_labels"].y_train.sum() >= sp["honest_time"].y_train.sum()
    assert sp["oracle"].y_train.sum() >= sp["honest_time"].y_train.sum()


def test_honest_exclude_drops_the_immature_window(worlds):
    df = worlds["cnp_card_testing"]
    neg = honest_split(df)
    exc = honest_split(df, immature="exclude", maturity_days=30)
    assert len(exc.train_idx) < len(neg.train_idx)
    t = df.event_time.astype("int64").to_numpy() / 1e9
    assert t[exc.train_idx].max() < neg.cutoff - 29 * 86400
    with pytest.raises(ValueError):
        honest_split(df, immature="bogus")


def test_compare_protocols_same_test_and_legacy(worlds):
    df = worlds["promo_abuse"].iloc[:8000].reset_index(drop=True)
    X = build_features(df, include_raw=True)
    from fraudkernel.baselines import HandRules

    r = compare_protocols(df, X, [HandRules])
    assert set(r.protocol) == set(PROTOCOLS) and r.n_test.nunique() == 1
    assert {"pr_auc", "case_recall", "test_cases", "dollars_stoppable"} <= set(r.columns)
    old = compare_protocols(df, X, [HandRules], same_test=False)
    assert set(old.protocol) == {"naive_random", "honest_time"}


def test_dollar_recall_uses_loss_not_hop_amounts(worlds):
    from fraudkernel.baselines import HandRules
    from fraudkernel.eval import run_split

    df = worlds["app_scam_mules"]
    X = build_features(df)
    sp = same_test_splits(df)["honest_time"]
    row = run_split(df, X, sp, HandRules)
    d = df.iloc[sp.test_idx]
    score = HandRules().fit(X.iloc[sp.train_idx]).score(X.iloc[sp.test_idx])
    want = M.dollar_recall(sp.y_test, score, d.loss_usd.to_numpy(), 0.01)
    on_amount = M.dollar_recall(sp.y_test, score, d.amount.to_numpy(), 0.01)
    assert row["dollar_recall"] == pytest.approx(want)
    assert abs(want - on_amount) > 1e-6 or math.isnan(want)


# ---- D5/D2: case metrics, cluster bootstrap
def _toy():
    t0 = pd.Timestamp("2026-01-01")
    return pd.DataFrame(
        {
            "event_time": [t0 + pd.Timedelta(hours=h) for h in (0, 1, 2, 3, 4, 5)],
            "case_id": [0, 0, 0, 1, 1, -1],
            "amount": [10.0, 500.0, 500.0, 20.0, 20.0, 5.0],
            "loss_usd": [10.0, 0.0, 0.0, 20.0, 0.0, 0.0],
        }
    )


def test_case_metrics_hand_computed():
    df = _toy()
    alerts = np.array([False, True, False, False, False, True])
    assert case_recall(df, alerts) == 0.5  # case 0 alerted, case 1 not
    tt = time_to_first_alert(df, alerts)
    assert tt["median_hours"] == 1.0 and tt["share_alerted"] == 0.5
    assert dollars_prevented_before_exit(df, alerts) == pytest.approx(
        10 / 30
    )  # case 0 alerted on hop 1 of 0..2: its $10 was still stoppable
    early = np.array([True, False, False, True, False, False])
    assert dollars_prevented_before_exit(df, early) == pytest.approx(1.0)  # both cases alerted before their last event
    assert case_recall(df.iloc[[5]].reset_index(drop=True), np.array([True])) != case_recall(
        df.iloc[[5]].reset_index(drop=True), np.array([True])
    )  # NaN: no case
    with pytest.raises(ValueError):
        case_recall(df, alerts[:3])


def test_cluster_bootstrap_is_wider_than_event_bootstrap():
    rng = np.random.default_rng(0)
    cl = np.repeat(np.arange(40), 50)
    y = (rng.random(40)[cl] < 0.5).astype(int)  # whole clusters are fraud or not
    s = y + rng.normal(0, 0.1, y.size)
    ev = bootstrap_ci(lambda a, b: a.mean(), y, s, n_boot=300)
    cc = bootstrap_ci(lambda a, b: a.mean(), y, s, n_boot=300, cluster=cl)
    assert (cc["hi"] - cc["lo"]) > 2 * (ev["hi"] - ev["lo"])
    with pytest.raises(ValueError):
        bootstrap_ci(lambda a: a.mean(), y, cluster=cl[:5])


# ---- D6: audit
def _scored(n=6000, unl=0.5):
    df = fk.make("cnp_card_testing", seed=1, n_events=n)
    rng = np.random.default_rng(0)
    out = pd.DataFrame({"event_time": df.event_time, "amount": df.amount, "score": rng.random(n) + 2 * df.is_fraud})
    lab = df.is_fraud.astype("float64")
    lab[rng.random(n) < unl] = np.nan
    lab[df.is_fraud == 1] = 1.0
    out["is_fraud"] = lab
    return out


def test_audit_accepts_missing_labels_with_explicit_choice():
    df = _scored()
    n_nan = int(df.is_fraud.isna().sum())
    t = prepare(df, Columns(label_time=None))
    assert t.unlabelled == n_nan and t.unlabelled_mode == "drop" and len(t.y) == len(df) - n_nan
    assert any(f"{n_nan:,}" in n for n in t.notes)
    t2 = prepare(df, Columns(label_time=None), unlabelled="negative")
    assert len(t2.y) == len(df)
    with pytest.raises(AuditInputError):
        prepare(df, Columns(label_time=None), unlabelled="maybe")
    bad = df.copy()
    bad["is_fraud"] = bad["is_fraud"].astype(object)
    bad.loc[0, "is_fraud"] = "x"
    with pytest.raises(AuditInputError):
        prepare(bad, Columns(label_time=None))


def test_audit_missing_column_error_lists_every_column():
    df = _scored().rename(columns={"score": "s"})
    df["a"] = df["b"] = df["c"] = df["d"] = df["e"] = df["f"] = df["g"] = df["h"] = 1
    df["legacy_score"] = 1
    with pytest.raises(AuditInputError) as e:
        prepare(df, Columns(label_time=None))
    assert "legacy_score" in str(e.value) and "'h'" in str(e.value)


def test_threshold_respects_capacity_and_curve_contains_optimum():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.2
    s = y * 1.0 + rng.normal(0, 0.5, 5000)
    amt = np.full(5000, 100.0)
    free = cost_optimal_threshold(y, s, amt)
    cap = cost_optimal_threshold(y, s, amt, max_alerts=100)
    assert free.alerts > 100 and cap.alerts <= 100 and cap.at_capacity
    assert cap.unconstrained_alerts == free.alerts and cap.unconstrained_net_benefit >= cap.net_benefit
    assert len(cap.curve) >= 50 and cap.alerts in set(cap.curve["alerts"])
    assert float(cap.curve.loc[cap.curve.alerts == cap.alerts, "net_benefit"].iloc[0]) == pytest.approx(cap.net_benefit)


def test_audit_report_names_drift_not_leakage_and_carries_provenance(tmp_path):
    df = _scored(unl=0.0)
    path = tmp_path / "s.parquet"
    df.to_parquet(path)
    tab = prepare(df, Columns(label_time=None))
    opts = AuditOptions(n_boot=20)
    res = run_audit(tab, opts, provenance=make_provenance(path, Columns(label_time=None), opts, len(df)))
    html = render_report(res)
    assert "Random split versus time split" not in html and "mixes the future into the past" not in html
    assert "Whole period versus latest period" in html and "Provenance" in html
    p = res["provenance"]
    assert len(p["input_sha256"]) == 64 and p["fraudkernel_version"] == fk.__version__ and p["seed"] == 0
    assert res["threshold"]["max_alerts"] >= res["threshold"]["alerts"]


# ---- D11: benchmark
def test_bench_spec_load_score():
    assert bench.spec()["version"] == "fk-bench-v1"
    task = bench.load("cnp_card_testing", 0, n_events=5000)
    assert not set(TRUTH_COLUMNS) & set(task.test.columns) and "label_as_of" in task.train.columns
    assert "label_as_of" not in task.test.columns
    r = bench.score("cnp_card_testing", 0, np.random.default_rng(0).random(len(task.test)), n_events=5000)
    assert r["version"] == "fk-bench-v1" and 0 <= r["recall_at_budget"]["estimate"] <= 1
    frame = pd.DataFrame({"event_id": task.test.event_id, "score": np.arange(len(task.test), dtype=float)})
    assert bench.score("cnp_card_testing", 0, frame, n_events=5000)["test_rows"] == len(task.test)
    with pytest.raises(ValueError):
        bench.score("cnp_card_testing", 0, [0.1, 0.2], n_events=5000)
    with pytest.raises(ValueError):
        bench.load("nope", 0)
    with pytest.raises(ValueError):
        bench.score("cnp_card_testing", 0, pd.DataFrame({"x": [1]}), n_events=5000)
