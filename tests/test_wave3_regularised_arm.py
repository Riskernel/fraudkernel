"""The regularised gradient-boosting arm: the model, its resumable jobs and its place in results.json and the bench table."""

from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudkernel.baselines import GradientBoosting, GradientBoostingTuned

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mr, st, br = _load("make_results"), _load("score_table"), _load("bench_reference")


def test_tuned_settings_are_the_documented_ones_and_the_untuned_reference_is_unchanged():
    t = GradientBoostingTuned()
    assert t.name == "gradient_boosting_tuned" and t.n_estimators == 400
    p = t._lgbm_params()
    assert (p["min_child_samples"], p["subsample"], p["subsample_freq"], p["colsample_bytree"], p["learning_rate"]) == (
        200, 0.8, 1, 0.8, 0.05,
    )  # fmt: skip
    u = GradientBoosting()
    assert u._lgbm_params() == {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31}  # the untuned reference
    assert u.name == "gradient_boosting"
    assert t._hgb_params()["min_samples_leaf"] == 200 and u._hgb_params() == {"max_iter": 200, "learning_rate": 0.05}


def test_tuned_model_fits_scores_and_is_deterministic():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1500, 4)), columns=list("abcd"))
    y = (X["a"] + 0.5 * rng.normal(size=1500) > 1.2).astype(int)
    s1 = GradientBoostingTuned(seed=3).fit(X, y).score(X)
    s2 = GradientBoostingTuned(seed=3).fit(X, y).score(X)
    assert np.array_equal(s1, s2) and s1.shape == (1500,)
    assert np.corrcoef(s1, y)[0, 1] > 0.3
    assert GradientBoostingTuned().fit(X, np.zeros(1500, dtype=int)).score(X).tolist() == [0.0] * 1500  # single class


def _synthetic(baseline: str, protocols: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for sc in mr.HEADLINE_SCENARIOS:
        for seed in range(4):
            for i, proto in enumerate(protocols):
                rows.append({"scenario": sc, "seed": seed, "baseline": baseline, "protocol": proto,
                             "recall_at_budget": 0.5 + 0.05 * i + 0.01 * seed, "auc": 0.9, "pr_auc": 0.5, "dollar_recall": 0.4,
                             "case_recall": 0.9, "case_within_1h": 0.5, "case_before_exit": 0.8, "n_test": 1000,
                             "test_fraud": 20, "test_cases": 10})  # fmt: skip
    return pd.DataFrame(rows)


def test_headline_tuned_has_the_headline_structure_without_the_protocol_it_does_not_score():
    df = _synthetic(mr.TUNED_BASELINE, st.TUNED_PROTOCOLS)
    h = mr.headline(df, 0.01, mr.TUNED_BASELINE)
    ato = h["ato_payout_change"]
    assert set(ato["gaps"]) == {"label_delay", "label_noise", "naive_vs_honest"}  # no honest_exclude in this arm
    assert ato["gaps"]["label_noise"]["n_seeds"] == 4 and ato["gaps"]["naive_vs_honest"]["n_positive"] == 4
    assert {"recall_honest", "recall_oracle", "recall_naive", "recall_matured"} <= set(ato)
    assert "unit_gaps" in ato and "dollar_recall" in ato["unit_gaps"]


def test_regularised_jobs_have_their_own_cache_key_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("FK_JOB_CACHE", str(tmp_path))
    calls = []

    def fake_table(df, scenario, budget=0.01, seed=0):
        calls.append(scenario)
        return _synthetic(mr.TUNED_BASELINE, st.TUNED_PROTOCOLS).query("scenario == @scenario and seed == 0").drop(columns="seed")

    monkeypatch.setattr(st, "build_table_tuned", fake_table)
    import fraudkernel

    monkeypatch.setattr(fraudkernel, "make", lambda *a, **k: None)
    a = st._reg_job(("cnp_card_testing", 0, 2_000_000, 0.01))
    b = st._reg_job(("cnp_card_testing", 0, 2_000_000, 0.01))
    assert calls == ["cnp_card_testing"], "the second call must come from the cache"
    assert (tmp_path / "reg_cnp_card_testing_s0_n2000000_b0.01.pkl").exists()
    assert a.equals(b) and list(a["seed"].unique()) == [0]
    assert not list(tmp_path.glob("cnp_card_testing_s0_n*_l*_a*.pkl")), "the headline cache keys are untouched"


def _row(model: str, v: float) -> dict:
    return {"scenario": "s", "seed": 0, "model": model, "test_fraud": 5, "test_cases": 3, "dollars_stoppable": 1.0,
            "recall_at_budget": v, "dollar_recall": v, "pr_auc": v, "case_recall": v}  # fmt: skip


def test_bench_reference_reuses_the_old_four_model_files_and_computes_only_the_new_model(tmp_path, monkeypatch):
    from fraudkernel import bench

    monkeypatch.setenv("FK_JOB_CACHE", str(tmp_path))
    old = tmp_path / "bench_s_s0_n100.pkl"
    old.write_bytes(pickle.dumps([_row(m, 0.1 * i) for i, m in enumerate(br.OLD_MODELS)]))
    before = old.read_bytes()
    fitted = []

    class Stub:
        def features(self, include_raw=True):
            return None, None

    monkeypatch.setattr(bench, "load", lambda *a, **k: Stub())
    monkeypatch.setattr(br, "_model_row", lambda name, *a, **k: fitted.append(name) or _row(name, 0.9))
    rows = br._job(("s", 0, 100))
    assert fitted == ["gb_pit_tuned"], "only the model without a cached row is fitted"
    assert [r["model"] for r in rows] == list(br.MODELS) and rows[-1]["recall_at_budget"] == 0.9
    assert rows[3]["recall_at_budget"] == pytest.approx(0.3)  # gb_pit came from the old file
    assert (tmp_path / "bench_s_s0_n100_mgb_pit_tuned.pkl").exists() and old.read_bytes() == before
    # a second call is fully cached: the task is never loaded
    monkeypatch.setattr(bench, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("task loaded")))
    assert br._job(("s", 0, 100)) == rows


def test_bench_table_shows_both_gb_rows_and_says_what_tuned_means():
    df = pd.DataFrame([{**_row(m, 0.5), "scenario": "cnp_card_testing", "seed": s} for m in br.MODELS for s in (0, 1)])
    md = br.render(df, 100, [0, 1])
    assert "`gb_pit`" in md and "`gb_pit_tuned`" in md
    assert "leaves of at least 200 rows" in md and "not tuned per seed" in md
