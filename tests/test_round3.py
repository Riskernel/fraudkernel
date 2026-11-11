"""Persona review round 2 fixes: whole-case test sets, honest stoppable dollars, audit selection warning, case-level gate.

Each test fails on the round-2 code (ea18cbe) and passes now.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel import bench
from fraudkernel.audit import Columns, prepare, render_report, run_audit
from fraudkernel.eval.cases import dollars_prevented_before_exit, time_to_first_alert
from fraudkernel.eval.splits import honest_split, same_test_splits

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app_world() -> pd.DataFrame:
    return fraudkernel.make("app_scam_mules", seed=0, n_events=60_000)


# ---- E2: the shared test set never splits a case ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_test_set_holds_whole_cases_only(app_world, seed):
    sp = same_test_splits(app_world, seed=seed)["honest_time"]
    in_test = np.zeros(len(app_world), dtype=bool)
    in_test[sp.test_idx] = True
    d = app_world.assign(in_test=in_test)
    cases = d[d.case_id >= 0]
    per_case = cases.groupby("case_id")["in_test"].agg(["all", "any"])
    split = per_case[per_case["any"] & ~per_case["all"]]
    assert len(split) == 0, f"{len(split)} cases are split between test and non-test"
    test_cases = per_case[per_case["all"]].index
    t = d["event_time"].astype("int64").to_numpy() / 1e9
    assert len(test_cases) > 0
    first = cases[cases.case_id.isin(test_cases)].groupby("case_id")["event_time"].min()
    assert (first.astype("int64") / 1e9 >= sp.cutoff).all(), "a tested case began before the cutoff"
    assert t.size == len(app_world)


def test_naive_pool_never_contains_a_test_row(app_world):
    sp = same_test_splits(app_world, seed=0)
    test = set(sp["naive_random"].test_idx.tolist())
    assert not test & set(sp["naive_random"].train_idx.tolist())
    assert all(np.array_equal(s.test_idx, sp["honest_time"].test_idx) for s in sp.values())


def test_drop_negatives_is_the_whole_window_drop_and_never_a_fraud_only_slab(app_world):
    ex = honest_split(app_world, immature="exclude")
    dn = honest_split(app_world, immature="drop_negatives")
    base = honest_split(app_world)
    assert np.array_equal(ex.train_idx, dn.train_idx) and len(ex.train_idx) < len(base.train_idx)
    t = app_world["event_time"].astype("int64").to_numpy() / 1e9
    young = t[dn.train_idx] >= base.cutoff - 30 * 86400
    assert not young.any(), "no row from the immature window may stay in training"
    with pytest.raises(ValueError):
        honest_split(app_world, immature="bogus")


# ---- E2: stoppable dollars mean what the name says -------------------------------------------------------------------


def _chain(alert_at: set[int], hops: int = 4) -> tuple[pd.DataFrame, np.ndarray]:
    """One APP-shaped case: the victim payment (loss_usd) sits on hop 0, mules move it on over the next hops."""
    df = pd.DataFrame(
        {
            "case_id": [7] * hops,
            "event_time": pd.to_datetime([f"2025-01-01 0{h}:00:00" for h in range(hops)]),
            "loss_usd": [1000.0] + [0.0] * (hops - 1),
            "amount": [1000.0] * hops,
        }
    )
    return df, np.array([h in alert_at for h in range(hops)])


def test_dollars_prevented_before_exit_counts_an_alert_on_a_middle_hop():
    df, a = _chain({2})
    assert dollars_prevented_before_exit(df, a) == pytest.approx(1.0)  # alerted at hop 2 of 0..3: money still moving


def test_dollars_prevented_zero_when_alert_only_on_exit_or_never():
    df, last = _chain({3})
    assert dollars_prevented_before_exit(df, last) == 0.0
    df, none = _chain(set())
    assert dollars_prevented_before_exit(df, none) == 0.0


def test_alert_on_the_first_hop_counts_for_a_multi_hop_case():
    df, a = _chain({0})  # the old definition credited only loss strictly after the alert: 0 for APP
    assert dollars_prevented_before_exit(df, a) == pytest.approx(1.0)


def test_time_to_first_alert_reports_shares_not_only_a_median():
    df, a = _chain({1})
    r = time_to_first_alert(df, a)
    assert r["share_within_1h"] == 1.0 and r["share_within_24h"] == 1.0 and r["share_before_exit"] == 1.0
    df2, b = _chain({3})
    r2 = time_to_first_alert(df2, b)
    assert r2["share_within_1h"] == 0.0 and r2["share_within_24h"] == 1.0 and r2["share_before_exit"] == 0.0


# ---- E3: audit drop mode ---------------------------------------------------------------------------------------------


def _unlabelled_frame(n: int = 4000, labelled: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.03).astype(float)
    score = np.clip(0.2 * y + rng.random(n) * 0.8, 0, 1)
    lab = np.where(rng.random(n) < labelled, y, np.nan)
    t = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.random(n)) * 20 * 86400, unit="s")
    return pd.DataFrame({"score": score, "is_fraud": lab, "event_time": t})


def test_drop_mode_sizes_the_queue_from_all_rows():
    df = _unlabelled_frame()
    cols = Columns(label_time=None, amount=None)
    drop = run_audit(prepare(df, cols, "drop"))
    neg = run_audit(prepare(df, cols, "negative"))
    assert drop["summary"]["queue_per_day"] == neg["summary"]["queue_per_day"]  # both from all 4000 rows
    assert drop["summary"]["rows_in_file"] == len(df)
    assert drop["summary"]["selected_sample"] is True and drop["summary"]["low_label_share"] is True
    assert neg["summary"]["selected_sample"] is False


def test_drop_mode_warns_before_the_tiles():
    html = render_report(run_audit(prepare(_unlabelled_frame(), Columns(label_time=None, amount=None), "drop")))
    assert "selected sample" in html
    assert html.index("selected sample") < html.index('class="tiles"')
    assert "labelled only; selected sample" in html  # in the lede too


# ---- E4: the R1 gate counts independent trials ------------------------------------------------------------------------


def test_gate_trial_units_count_a_burst_as_one_case():
    from fraudkernel.algogen.rules import _trial_units, _unit_counts
    from fraudkernel.features.schema import DEFAULT_SCHEMA

    # 30 probes of one card-testing case and 5 fraud events of another, plus 10 legitimate events of two accounts
    case = np.array([1] * 30 + [2] * 5 + [-1] * 10)
    acct = np.array([9] * 30 + [8] * 5 + [100] * 5 + [101] * 5)
    y = np.array([1] * 35 + [0] * 10)
    unit = _trial_units(pd.DataFrame({"case_id": case, "account_id": acct}), y, DEFAULT_SCHEMA)
    n_units, tp_units = _unit_counts(np.ones(45, dtype=bool), y, unit)
    assert tp_units == 2 and n_units == 4  # 35 true-positive events are only 2 independent cases


def test_gate_table_reports_alerted_cases():
    from fraudkernel.algogen.rules import run_gate, scripted_bad_proposer

    df = fraudkernel.make("cnp_card_testing", seed=0, n_events=60_000)
    rep = run_gate(df, {"bad": scripted_bad_proposer}, precision_floor=0.2)
    t = rep.table[rep.table.tested]
    assert {"n_units_alerted", "n_cases_alerted"} <= set(t.columns)
    assert (t.n_cases_alerted <= t.test_tp).all() and (t.n_units_alerted <= t.test_alerts).all()


# ---- E3: shipped audit artifacts carry honest provenance --------------------------------------------------------------


@pytest.mark.parametrize("name", ["results/audit_demo.json", "results/sparkov/sparkov_audit.json"])
def test_audit_artifact_sha_is_a_commit_that_has_the_provenance_code(name):
    prov = json.loads((ROOT / name).read_text())["provenance"]
    sha = prov["git_sha"]
    assert prov["git_dirty"] is False and sha and not sha.endswith("-dirty")
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    if run("rev-parse", "--git-dir").returncode != 0 or run("cat-file", "-e", sha).returncode != 0:
        pytest.skip("not a git checkout with this history")
    assert run("merge-base", "--is-ancestor", sha, "HEAD").returncode == 0
    assert run("cat-file", "-e", f"{sha}:src/fraudkernel/audit/__init__.py").returncode == 0
    assert "_git_state" in run("show", f"{sha}:src/fraudkernel/audit/__init__.py").stdout


# ---- E1: the benchmark ------------------------------------------------------------------------------------------------


def test_bench_v1_spec_and_label_stream():
    s = bench.spec()
    assert s["version"] == "fk-bench-v1" and len(s["seeds"]) >= 10 and s["min_test_cases"] == 30
    task = bench.load("cnp_card_testing", 0, n_events=60_000)
    assert {"event_id", "label", "label_time"} <= set(task.labels.columns) and len(task.labels) > 0
    assert (task.labels.label_time.notna()).all()
    assert len(task.stream) >= len(task.train) + len(task.test)
    Xtr, Xte = task.features(include_raw=True)
    assert len(Xtr) == len(task.train) and len(Xte) == len(task.test)
    assert any(c.endswith("_known_fraud") for c in Xtr.columns), "the label-feature family must be buildable from bench inputs"
    assert "is_fraud" not in task.stream.columns and "case_id" not in task.stream.columns


def test_bench_reference_run_recorded_enough_cases():
    p = ROOT / "results" / "bench_v1.json"
    if not p.exists():
        pytest.skip("results/bench_v1.json is generated by scripts/bench_reference.py")
    r = json.loads(p.read_text())
    assert r["version"] == "fk-bench-v1" and r["n_events"] == bench.spec()["n_events"]
    assert r["min_test_cases"] >= bench.spec()["min_test_cases"]
    assert len(r["seeds"]) >= 10
    assert all(not (isinstance(v, float) and math.isnan(v)) for row in r["rows"] for v in [row["test_cases"]])


# ---- E5, E6: stylized facts and the real-data split -----------------------------------------------------------------


def _script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_stylized_facts_table_renders_with_and_without_public_columns():
    sf = _script("stylized_facts")
    sim = sf.simulated(20_000, 0)
    assert set(sim) == set(sf.SCENARIOS)
    r = {"simulator": sim, "public": {}, "sources": sf.SOURCES}
    md = sf.render_md(r)
    assert "Visa dispute window 120 calendar days" in md and "12 CFR 1005.11" in md
    assert all(d["label_delay_days"]["max"] <= 120.5 for d in sim.values() if "label_delay_days" in d)


def test_creditcard_split_runs_on_a_tiny_synthetic_standin():
    cc = _script("creditcard_split")
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(rng.uniform(0, 48 * 3600, n))
    df["Amount"] = rng.lognormal(3, 1, n)
    df["Class"] = (rng.random(n) < 0.02).astype(int)
    df.loc[df.Class == 1, "V1"] += 3.0
    out = cc.run(df, seeds=(0, 1), n_boot=20)
    assert out["rows"] == n and set(out["gap_random_minus_time"]) == {"recall", "pr_auc"}
    assert out["random"]["recall_at_budget"]["mean"] >= 0
    json.dumps(out, allow_nan=False)
