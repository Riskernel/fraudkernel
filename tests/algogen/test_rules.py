from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel.algogen import (
    LLMClient,
    ProposerContext,
    RuleError,
    enumerator_proposer,
    llm_proposer,
    parse_rule,
    run_gate,
    scripted_bad_proposer,
)
from fraudkernel.algogen.rules import FORBIDDEN_FIELDS, rule_prompt
from fraudkernel.algogen.stats import adjust, benjamini_hochberg, holm, precision_pvalue, wilson_interval

FIELDS = ["amount", "device_id_cnt_24h", "account_id_n_prior"]


def rule(field="amount", op=">=", value=10, **kw):
    return {"name": "r", "if": [{"field": field, "op": op, "value": value}], **kw}


# ---------------------------------------------------------------- statistics
def test_wilson_matches_textbook_value():
    lo, hi = wilson_interval(5, 10, 0.05)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


def test_wilson_edges():
    assert all(np.isnan(wilson_interval(0, 0)))
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2
    with pytest.raises(ValueError):
        wilson_interval(5, 3)


def test_holm_and_bh_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert holm([]).size == 0 and benjamini_hochberg([]).size == 0


def test_adjusted_is_never_smaller_than_raw_and_method_checked():
    p = np.array([0.001, 0.2, 0.04, 0.5])
    for m in ("holm", "bh"):
        assert (adjust(p, m) >= p - 1e-12).all()
    assert adjust(p, "none").tolist() == p.tolist()
    with pytest.raises(ValueError):
        adjust(p, "bonferroni-ish")


def test_precision_pvalue_direction():
    assert precision_pvalue(45, 50, 0.5) < 0.001
    assert precision_pvalue(10, 50, 0.5) > 0.99
    assert precision_pvalue(0, 0, 0.5) == 1.0


# ---------------------------------------------------------------- grammar
def test_valid_rule_parses_and_evaluates_without_eval():
    r = parse_rule({"name": "x", "if": [{"field": "amount", "op": ">=", "value": 10},
                                         {"field": "device_id_cnt_24h", "op": "<", "value": 3}]}, FIELDS)  # fmt: skip
    X = pd.DataFrame({"amount": [5, 20, 20, np.nan], "device_id_cnt_24h": [0, 1, 9, 0], "account_id_n_prior": [0] * 4})
    assert r.mask(X).tolist() == [False, True, False, False]
    assert r.text() == "amount >= 10 AND device_id_cnt_24h < 3"


@pytest.mark.parametrize(
    "bad,category",
    [
        ("amount > 10", "grammar"),
        ([], "grammar"),
        ({"if": []}, "grammar"),
        ({"if": [{"field": "amount", "op": ">=", "value": 1}] * 4}, "grammar"),
        ({"if": [{"field": "amount", "op": "==", "value": 1}]}, "grammar"),
        ({"if": [{"field": "amount", "op": ">=", "value": "1"}]}, "grammar"),
        ({"if": [{"field": "amount", "op": ">=", "value": True}]}, "grammar"),
        ({"if": [{"field": "amount", "op": ">=", "value": float("inf")}]}, "grammar"),
        ({"if": [{"field": "amount", "op": ">=", "value": 1, "x": 1}]}, "grammar"),
        ({"if": [{"field": "nope", "op": ">=", "value": 1}]}, "grammar"),
        ({"if": [{"field": "__import__('os').system('x')", "op": ">=", "value": 1}]}, "grammar"),
        ({"if": [{"field": 3, "op": ">=", "value": 1}]}, "grammar"),
        ({"if": [{"field": "amount", "op": ">=", "value": 1}], "extra": 1}, "grammar"),
        (rule("is_fraud"), "forbidden"),
        (rule("label_time", "<", 1e18), "forbidden"),
        (rule("observed_label"), "forbidden"),
        (rule("case_id"), "forbidden"),
    ],
)
def test_bad_rules_are_rejected_with_the_right_category(bad, category):
    with pytest.raises(RuleError) as e:
        parse_rule(bad, FIELDS + ["is_fraud", "label_time"])
    assert e.value.category == category


def test_forbidden_beats_allowed_list_and_protected_fields_are_screened():
    with pytest.raises(RuleError) as e:
        parse_rule(rule("amount"), FIELDS, protected=["amount"])
    assert e.value.category == "forbidden"
    assert {"is_fraud", "observed_label", "label_time", "case_id", "loss_usd"} <= FORBIDDEN_FIELDS


# ---------------------------------------------------------------- the gate
def good_rule(_ctx):
    return [{"name": "burst device", "if": [{"field": "device_id_cnt_24h", "op": ">=", "value": 5}]}]


def test_gate_admits_a_real_rule_at_a_low_floor_and_refuses_at_a_high_one(frame):
    lo = run_gate(frame, {"p": good_rule}, precision_floor=0.20)
    hi = run_gate(frame, {"p": good_rule}, precision_floor=0.95)
    assert lo.table.status.tolist() == ["admitted"] and hi.table.status.tolist() == ["not_admitted"]
    assert "Wilson" in hi.table.reason.iloc[0] or "adjusted p" in hi.table.reason.iloc[0]


def test_gate_blocks_every_leak_in_the_scripted_bad_proposer(frame):
    rep = run_gate(frame, {"bad": scripted_bad_proposer}, precision_floor=0.2)
    t = rep.table
    leaks = t[t.name.str.startswith("leak")]
    assert len(leaks) == 3 and (leaks.status == "rejected_forbidden").all()
    assert (t[t.name == "malformed"].status == "rejected_grammar").all()
    assert (leaks.test_alerts.isna()).all()  # never evaluated on the test window


def test_test_window_stops_before_labels_could_be_missing(frame):
    rep = run_gate(frame, {"p": good_rule}, precision_floor=0.2, maturity_days=30)
    last = pd.to_datetime(frame.event_time).astype("int64").max() / 1e9
    assert rep.test_end == pytest.approx(last - 30 * 86400)
    assert rep.cutoff < rep.test_end


def test_correction_is_applied_per_proposer_family(frame):
    rep = run_gate(frame, {"enum": enumerator_proposer}, precision_floor=0.2, k=8)
    t = rep.table[rep.table.tested]
    assert (t.p_adjusted >= t.p_value - 1e-12).all()
    assert (t.p_adjusted > t.p_value + 1e-12).any() or len(t) == 1  # correction bites somewhere (maxima can both clip at 1)
    bh = run_gate(frame, {"enum": enumerator_proposer}, precision_floor=0.2, k=8, correction="bh")
    assert (bh.table.p_adjusted.dropna() <= t.p_adjusted.reindex(bh.table.index).dropna() + 1e-12).all()


def test_dollar_columns_are_descriptive_only(frame):
    """Changing dollar amounts must not change who is admitted."""
    rep = run_gate(frame, {"p": good_rule, "e": enumerator_proposer}, precision_floor=0.2)
    f2 = frame.copy()
    f2["loss_usd"] = f2["loss_usd"] * 1000
    rep2 = run_gate(f2, {"p": good_rule, "e": enumerator_proposer}, precision_floor=0.2)
    assert rep.table.status.tolist() == rep2.table.status.tolist()
    assert (rep2.table.fraud_usd_caught.dropna() >= rep.table.fraud_usd_caught.dropna()).all()
    assert {"fraud_usd_caught", "alert_amount_usd"} <= set(rep.table.columns)


def test_proposers_get_identical_context(frame):
    seen = []

    def spy(name):
        def p(ctx):
            seen.append((name, len(ctx.y_train), int(ctx.y_train.sum()), tuple(ctx.fields), ctx.k))
            return []

        return p

    run_gate(frame, {"a": spy("a"), "b": spy("b")}, precision_floor=0.2)
    assert seen[0][1:] == seen[1][1:]


def test_failing_and_empty_proposers_are_results_not_crashes(frame):
    def boom(_ctx):
        raise RuntimeError("model down")

    rep = run_gate(frame, {"boom": boom, "empty": lambda c: []}, precision_floor=0.2)
    assert rep.table.status.tolist() == ["rejected_grammar"]
    assert "model down" in rep.table.reason.iloc[0]
    assert "empty" not in rep.summary().index  # nothing proposed, nothing to count


def test_all_empty_proposers_give_an_empty_report(frame):
    rep = run_gate(frame, {"a": lambda c: []}, precision_floor=0.2)
    assert rep.table.empty and rep.summary().empty and rep.admitted == {"a": []}


def test_duplicate_rules_counted_once(frame):
    rep = run_gate(frame, {"d": lambda c: good_rule(c) * 3}, precision_floor=0.2)
    assert len(rep.table) == 1


def test_gate_argument_checks(frame):
    with pytest.raises(ValueError):
        run_gate(frame, {}, precision_floor=0.0)
    with pytest.raises(ValueError):
        run_gate(frame, {}, precision_floor=0.2, cutoff_frac=1.5)
    with pytest.raises(ValueError, match="maturity"):
        run_gate(frame, {}, precision_floor=0.2, maturity_days=10_000)


def test_summary_counts_add_up(frame):
    rep = run_gate(frame, {"enum": enumerator_proposer, "bad": scripted_bad_proposer}, precision_floor=0.2)
    s = rep.summary()
    assert (s.proposed == s.rejected_grammar + s.rejected_forbidden + s.tested).all()
    assert s.loc["enum", "admitted"] == len(rep.admitted["enum"])


def test_enumerator_is_deterministic(frame):
    a = run_gate(frame, {"e": enumerator_proposer}, precision_floor=0.2).table
    b = run_gate(frame, {"e": enumerator_proposer}, precision_floor=0.2).table
    pd.testing.assert_frame_equal(a, b)


def test_scripted_bad_proposer_without_fraud_rows_does_not_crash():
    X = pd.DataFrame({"amount": np.arange(100.0)})
    ctx = ProposerContext(X, np.zeros(100, dtype=int), ["amount"], k=8)
    out = scripted_bad_proposer(ctx)
    assert len(out) == 4  # only the fixed leak and malformed probes


# ---------------------------------------------------------------- the LLM proposer from the shipped cassette
def test_llm_proposer_replays_shipped_cassette_and_gate_judges_it():
    from fraudkernel.algogen.demo import CASSETTES, RULE_PRECISION_FLOOR, demo_frame

    df = demo_frame()
    client = LLMClient.replay(CASSETTES["r1"])
    rep = run_gate(df, {"llm": llm_proposer(client)}, precision_floor=RULE_PRECISION_FLOOR)
    assert len(rep.table) == 8 and client.calls == 0 and client.spent_usd == 0.0
    assert set(rep.table.status) <= {"admitted", "not_admitted", "rejected_grammar", "rejected_forbidden"}


def test_llm_proposer_accepts_wrapped_object_answers():
    from fraudkernel.algogen.llm import LLMResponse

    class Stub:
        def complete(self, *a, **k):
            return LLMResponse('{"rules": [{"name": "a", "if": []}]}', "live")

    X = pd.DataFrame({"amount": [1.0, 2.0]})
    ctx = ProposerContext(X, np.array([0, 1]), ["amount"], k=1)
    assert llm_proposer(Stub())(ctx) == [{"name": "a", "if": []}]
    assert "amount" in rule_prompt(ctx) and "JSON" in rule_prompt(ctx)
