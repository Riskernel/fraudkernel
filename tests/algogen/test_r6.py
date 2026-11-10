"""R6 (class (a), held): variant validation, evaluation on small worlds, and an offline replay from the cassette."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fraudkernel.algogen import LLMClient, validate_scenario
from fraudkernel.algogen.demo import CASSETTES
from fraudkernel.algogen.detector import wrap_detector
from fraudkernel.algogen.r6 import (
    ATTACK_FIELDS,
    HELD_FIXED,
    R6Config,
    evades,
    grid_variant_proposer,
    llm_variant_proposer,
    rank_results,
    run_r6,
    scripted_bad_variant_proposer,
    validate_variant,
)
from fraudkernel.algogen.scenarios import RANGES
from fraudkernel.sim import list_scenarios

CRED_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY")
SC = "cnp_card_testing"
SMALL = R6Config(n_events=6_000, seeds=(0, 1))


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("changes", [{"fraud_blend_skilled": 1.4}, {"mule_pool_factor": 0.5}])
def test_out_of_range_is_rejected_with_the_range_message(changes):
    v, problems = validate_variant({"changes": changes}, "app_scam_mules")
    assert v is None and "outside the allowed range" in problems[0]


@pytest.mark.parametrize("field", sorted(HELD_FIXED))
def test_every_held_fixed_field_is_rejected_with_its_reason(field):
    v, problems = validate_variant({"changes": {field: RANGES[field][0]}}, SC)
    assert v is None and HELD_FIXED[field] in problems[0]


@pytest.mark.parametrize(
    "raw",
    [
        {"changes": {"card_test_speed": 0.1}},
        {"changes": {"mule_life_days": "long"}},
        {"changes": {"mule_life_days": float("nan")}},
        {"changes": {"mule_life_days": float("inf")}},
        {"changes": {"fraud_skilled_rate": True}},
        {"changes": {}},
        {"changes": {"fraud_skilled_rate": 0.5}, "extra": 1},
        {"scenario": "promo_abuse", "changes": {"fraud_skilled_rate": 0.9}},
        ["not", "an", "object"],
    ],
)
def test_malformed_proposals_are_rejected_without_raising(raw):
    v, problems = validate_variant(raw, SC)
    assert v is None and problems


def test_sloppy_above_skilled_on_the_merged_config_is_rejected():
    v, problems = validate_variant({"changes": {"fraud_blend_sloppy": 0.95}}, SC)
    assert v is None and "at least" in problems[0]


def test_range_handling_is_the_simulators_own():
    for changes in ({"fraud_skilled_rate": 0.7}, {"mule_pool_factor": 30}, {"fraud_blend_skilled": 1.2}):
        ours, problems = validate_variant({"changes": changes, "description": "d"}, SC)
        theirs, their_problems = validate_scenario(
            {"scenario": SC, "options": changes, "rationale": "d"}, scenarios=list_scenarios()
        )
        assert (ours is None) == (theirs is None)
        assert ours is None or ours.changes == theirs.options
        assert problems == their_problems or ours is None


def test_scripted_bad_proposer_is_all_rejected_and_nothing_is_rendered():
    raws = scripted_bad_variant_proposer(SC, SMALL)
    assert len(raws) == 8 and all(validate_variant(r, SC)[0] is None for r in raws)
    rep = run_r6({"bad": scripted_bad_variant_proposer}, SMALL)
    assert len(rep.results) == 0 and len(rep.rejected) == 16


def test_attack_and_held_fields_cover_the_simulator_ranges_exactly():
    assert set(ATTACK_FIELDS) | set(HELD_FIXED) == set(RANGES)
    assert not set(ATTACK_FIELDS) & set(HELD_FIXED)


# ---------------------------------------------------------------- evaluation
def test_grid_run_is_deterministic():
    one = run_r6({"grid": grid_variant_proposer}, SMALL)
    two = run_r6({"grid": grid_variant_proposer}, SMALL)
    pd.testing.assert_frame_equal(one.results, two.results)
    assert len(one.results) == 16 and len(one.rejected) == 4  # 2 scenarios x 8 accepted; 2 x 2 break skilled >= sloppy


def test_defaults_as_changes_have_no_effect_and_zero_drop():
    same = lambda sc, cfg: [{"changes": {"fraud_skilled_rate": 0.4}}]  # noqa: E731  (the default)
    rep = run_r6({"same": same}, R6Config(scenarios=(SC,), n_events=6_000, seeds=(0, 1)))
    row = rep.results.iloc[0]
    assert row.no_effect and row.recall_drop_min == 0.0 and row.recall_drop_max == 0.0


def test_mule_fields_do_nothing_in_the_card_scenario():
    mules = lambda sc, cfg: [{"changes": {"mule_pool_factor": 30.0}}]  # noqa: E731
    rep = run_r6({"m": mules}, R6Config(scenarios=(SC,), n_events=6_000, seeds=(0, 1)))
    assert bool(rep.results.iloc[0].no_effect)


def test_ranking_follows_the_mean_drop_only():
    frame = pd.DataFrame({"id": ["b", "a", "c"], "recall_drop_mean": [0.05, 0.05, 0.20], "recall_drop_min": [-9.0, 0.0, 0.0]})
    out = rank_results(frame)
    assert list(out["id"]) == ["c", "a", "b"] and list(out["rank"]) == [1, 2, 3]


def test_evades_rule_at_the_boundary():
    assert evades([0.10, 0.10], 0.10)
    assert evades([0.01, 0.19], 0.10)  # mean exactly 0.10, min above zero
    assert not evades([0.0, 0.20], 0.10)  # min of zero
    assert not evades([0.05, 0.05], 0.10)
    assert not evades([], 0.10)


def test_a_users_own_detector_plugs_in_through_wrap_detector():
    const = wrap_detector(lambda frame: np.zeros(len(frame)), cutoff_s=1.7357e9, name="constant")
    first = lambda sc, cfg: [{"changes": {"fraud_skilled_rate": 0.9}, "description": "more skilled"}]  # noqa: E731
    rep = run_r6({"p": first}, R6Config(scenarios=(SC,), n_events=6_000, seeds=(0,)), detectors={SC: const})
    assert rep.detectors == {SC: "constant"} and len(rep.results) == 1
    assert math.isfinite(rep.results.iloc[0].recall_baseline)


# ---------------------------------------------------------------- replay
def test_replay_needs_no_key_and_no_network(monkeypatch):
    for k in CRED_VARS:
        monkeypatch.delenv(k, raising=False)
    sources: list[str] = []
    client = LLMClient.replay(CASSETTES["r6"])
    real = client.complete

    def spy(*a, **kw):
        r = real(*a, **kw)
        sources.append(r.source)
        return r

    client.complete = spy  # type: ignore[method-assign]
    proposers = {"llm": llm_variant_proposer(client), "grid": grid_variant_proposer}
    one = run_r6(proposers, SMALL)
    two = run_r6(proposers, SMALL)
    assert client.calls == 0 and client.spent_usd == 0.0
    assert len(sources) == 4 and set(sources) == {"cassette"}  # 2 scenarios x 2 runs
    pd.testing.assert_frame_equal(one.results, two.results)
    pd.testing.assert_frame_equal(one.rejected, two.rejected)
