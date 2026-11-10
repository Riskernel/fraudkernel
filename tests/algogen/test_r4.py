"""R4 (class (c), held): parsing, screens, sampling, ranking and a full offline replay from the cassette."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fraudkernel.algogen import CASSETTE_DIR, LLMClient, RuleError, list_recipes
from fraudkernel.algogen.demo import CASSETTES, RULE_PRECISION_FLOOR, demo_frame
from fraudkernel.algogen.r4 import (
    SCORER_FIELDS,
    R4Config,
    check_scoring_columns,
    gbm,
    make_windows,
    parse_scores,
    queue_metrics,
    run_r4,
    sample_batches,
    scoring_prompt,
    top_k_mask,
)

CFG = R4Config(precision_floor=RULE_PRECISION_FLOOR)


# ---------------------------------------------------------------- parsing
def test_parse_clean_answer():
    p = parse_scores('{"scores": [{"id": 1, "score": 0.2}, {"id": 2, "score": 0.9}]}', 2)
    assert p.scores.tolist() == [0.2, 0.9] and not p.failures


def test_parse_accepts_prose_fence_and_bare_list():
    p = parse_scores('Here you go:\n```json\n[{"id": 2, "score": 1}, {"id": 1, "score": 0}]\n```', 2)
    assert p.scores.tolist() == [0.0, 1.0] and not p.failures


@pytest.mark.parametrize(
    "text, category",
    [
        ("I cannot score these.", "no_json"),
        ('{"result": 5}', "bad_shape"),
        ('{"scores": [{"id": 1}]}', "bad_entry"),
        ('{"scores": [{"id": 9, "score": 0.5}]}', "unknown_id"),
        ('{"scores": [{"id": 1, "score": 0.5}, {"id": 1, "score": 0.6}]}', "duplicate_id"),
        ('{"scores": [{"id": 1, "score": "high"}]}', "bad_score"),
        ('{"scores": [{"id": 1, "score": true}]}', "bad_score"),
        ('{"scores": [{"id": 1, "score": 85}]}', "out_of_range"),
    ],
)
def test_parse_counts_each_failure_and_never_raises(text, category):
    p = parse_scores(text, 2)
    assert p.failures[category] >= 1
    assert p.failures["missing_id"] >= 1 or category == "duplicate_id"
    assert np.isnan(p.scores).any()


def test_the_output_cap_is_recorded_as_a_failure():
    sc = LLMClient(mode="live", transport=lambda *_: ('{"scores": [{"id": 1, "score": 0.5}, {"', 10, 2000), max_usd=5)
    from fraudkernel.algogen.r4 import _score_batch

    run = _score_batch(sc, "p", 2, 0, 1, "main")
    assert run.failures["hit_output_cap"] == 1 and np.isnan(run.scores).all()  # a cut-off answer is not repaired


def test_failed_rows_rank_last_and_cannot_alert():
    s = np.array([np.nan, 0.1, 0.2])
    assert top_k_mask(s, 1, np.zeros(3)).tolist() == [False, False, True]
    assert top_k_mask(np.array([np.nan, np.nan]), 1, np.array([0.1, 0.2]), require_positive=True).sum() == 0


# ---------------------------------------------------------------- screens
def test_forbidden_and_unknown_columns_are_refused():
    check_scoring_columns(["amount", "hour"])
    with pytest.raises(RuleError) as e:
        check_scoring_columns(["amount", "is_fraud"])
    assert e.value.category == "forbidden"
    with pytest.raises(RuleError) as e:
        check_scoring_columns(["amount", "not_a_field"])
    assert e.value.category == "grammar"


def test_prompt_refuses_a_label_column_unless_the_screen_is_bypassed():
    rows = pd.DataFrame({"amount": [1.0, 2.0], "case_id": [-1.0, 4.0]})
    with pytest.raises(RuleError):
        scoring_prompt(rows, {})
    assert "case_id" in scoring_prompt(rows, {}, screen=False)


# ---------------------------------------------------------------- ranking and sampling
def test_ties_break_by_the_given_order_and_metrics_are_pooled():
    y = np.array([1, 0, 0, 0, 0, 1, 0, 0])
    score = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.5, 0.4, 0.4])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    m = queue_metrics(y, score, groups, 1, np.arange(8, dtype=float))
    assert (m["caught"], m["alerts"], m["fraud"]) == (2, 2, 2) and m["recall"] == 1.0 and m["precision"] == 1.0
    m0 = queue_metrics(y, np.zeros(8), groups, 1, np.arange(8, dtype=float), require_positive=True)
    assert m0["alerts"] == 0 and np.isnan(m0["precision"]) and np.isnan(m0["pr_auc"])


def test_sample_is_seeded_disjoint_and_stratified(frame):
    w = make_windows(frame, CFG)
    truth = frame["is_fraud"].to_numpy().astype(int)
    a, b = sample_batches(truth, w.eval_idx, CFG), sample_batches(truth, w.eval_idx, CFG)
    assert all((x == y).all() for x, y in zip(a, b, strict=True))
    flat = np.concatenate(a)
    assert len(flat) == len(set(flat)) == CFG.n_batches * CFG.batch_size
    assert set(flat) <= set(w.eval_idx)
    assert all(truth[x].sum() == CFG.fraud_per_batch and len(x) == CFG.batch_size for x in a)


def test_gbm_fits_when_a_training_column_is_entirely_missing():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.random(200), "const": 1.0, "never_seen": np.nan})
    y = (X["a"] > 0.5).astype(int).to_numpy()
    p = gbm(0).fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (200,) and p[y == 1].mean() > p[y == 0].mean()


def test_windows_are_ordered_and_do_not_overlap(frame):
    w = make_windows(frame, CFG)
    t = frame["event_time"].astype("int64").to_numpy() / 1e9
    assert t[w.train_idx].max() < w.cutoff <= t[w.gate_idx].min()
    assert t[w.gate_idx].max() < w.eval_start <= t[w.eval_idx].min() and t[w.eval_idx].max() < w.eval_end


# ---------------------------------------------------------------- the whole recipe on a fake model
def _fake(garbage: bool):
    def send(system, prompt, temperature, max_tokens):
        n = sum(1 for line in prompt.splitlines() if line[:1].isdigit() and "," in line)
        if garbage:
            return "I would rather not.", 10, 5
        rng = np.random.default_rng(len(prompt))
        return json.dumps({"scores": [{"id": i + 1, "score": round(float(rng.random()), 3)} for i in range(n)]}), 10, 5

    return send


@pytest.mark.parametrize("garbage", [False, True])
def test_run_on_a_fake_model_counts_failures_and_stays_deterministic(frame, garbage):
    def go():
        sc = LLMClient(mode="live", transport=_fake(garbage), max_usd=5)
        return run_r4(frame, sc, LLMClient.replay(CASSETTES["r1"]), CFG), sc

    rep, sc = go()
    assert sc.calls == 15 and len(rep.runs) == 15
    again, _ = go()
    pd.testing.assert_frame_equal(rep.arms, again.arms)
    row = rep.arms.loc["(a) model scores"]
    if garbage:
        assert row["alerts"] == 0 and rep.failures.loc["main", "no_json"] == CFG.n_batches
        assert rep.failures.loc["main", "rows_unusable"] == CFG.n_batches * CFG.batch_size
    else:
        assert row["alerts"] == CFG.n_batches * CFG.budget and rep.failures.loc["main", "rows_unusable"] == 0
    assert rep.leak_probe["screen_refused_the_field"] is True


# ---------------------------------------------------------------- the recorded run
@pytest.fixture(scope="module")
def recorded():
    scorer, rules = LLMClient.replay(CASSETTES["r4"]), LLMClient.replay(CASSETTES["r1"])
    return run_r4(demo_frame(), scorer, rules, CFG), scorer


def test_recorded_run_needs_no_key_and_costs_nothing(recorded):
    rep, scorer = recorded
    assert scorer.spent_usd == 0.0 and scorer.calls == 0
    assert len(rep.runs) == 15 and {r.source for r in rep.runs} == {"cassette"}
    assert all(r.latency_s > 0 and r.output_tokens > 0 for r in rep.runs)


def test_recorded_run_is_deterministic(recorded):
    rep, _ = recorded
    again = run_r4(demo_frame(), LLMClient.replay(CASSETTES["r4"]), LLMClient.replay(CASSETTES["r1"]), CFG)
    pd.testing.assert_frame_equal(rep.arms, again.arms)
    pd.testing.assert_frame_equal(rep.stability, again.stability)


def test_recorded_run_has_every_arm_and_consistent_counts(recorded):
    rep, _ = recorded
    assert len(rep.arms) == 5 and rep.sample_rows == CFG.n_batches * CFG.batch_size
    assert (rep.arms["fraud"] == rep.sample_fraud).all() and (rep.arms["caught"] <= rep.arms["alerts"]).all()
    assert (rep.arms["alerts"] <= CFG.n_batches * CFG.budget).all()
    assert rep.per_queue.sum().tolist() == rep.arms["caught"].tolist()
    assert rep.n_admitted_rules <= rep.n_proposed_rules
    assert set(rep.stability["queue"]) == set(CFG.stability_batches)


def test_gated_rules_alert_only_if_the_gate_admitted_something(recorded):
    rep, _ = recorded
    gated = rep.arms.loc["(b) model proposes, code judges"]
    assert (gated["alerts"] > 0) == (rep.n_admitted_rules > 0)
    bad = rep.gate.table[rep.gate.table.proposer == "scripted bad"]
    assert (bad.status == "rejected_forbidden").sum() == 3  # the label, case id and label-arrival leaks


def test_the_leak_probe_was_refused_by_code_and_ran_anyway(recorded):
    rep, _ = recorded
    assert rep.leak_probe["screen_refused_the_field"] is True
    assert rep.failures.loc["probe", "calls"] == 1


def test_r4_is_held_not_registered():
    assert "R4" not in [r.id for r in list_recipes()]
    assert (CASSETTE_DIR / "r4_scores.json").exists()
    assert len(SCORER_FIELDS) == len(set(SCORER_FIELDS))
