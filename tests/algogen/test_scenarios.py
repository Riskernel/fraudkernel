from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel.algogen import LLMClient, ScenarioProposal, propose_scenario, render_case, validate_scenario
from fraudkernel.algogen.demo import CASSETTES, DEMO_CASES
from fraudkernel.algogen.scenarios import AUC_CEILING, RANGES, scenario_prompt, signal_aucs
from fraudkernel.sim import SimConfig, list_scenarios

SCEN = {"app_scam_mules": "x", "cnp_card_testing": "y"}


def test_every_tunable_option_is_a_real_simconfig_field():
    fields = set(SimConfig(scenario="cnp_card_testing").as_dict())
    assert set(RANGES) <= fields, sorted(set(RANGES) - fields)


def test_every_default_sits_inside_its_documented_range():
    cfg = SimConfig(scenario="cnp_card_testing")
    for k, (lo, hi, _) in RANGES.items():
        v = getattr(cfg, k)
        assert v is None or lo <= v <= hi, k


def test_valid_proposal_is_accepted_with_int_coercion():
    p, problems = validate_scenario({"scenario": "app_scam_mules", "options": {"horizon_days": 90.4, "fraud_rate": 0.01},
                                     "rationale": "r"}, SCEN)  # fmt: skip
    assert problems == [] and p == ScenarioProposal("app_scam_mules", {"horizon_days": 90, "fraud_rate": 0.01}, "r")


@pytest.mark.parametrize(
    "raw,needle",
    [
        ("text", "JSON object"),
        ({"scenario": "nope"}, "not one of"),
        ({"scenario": "app_scam_mules", "options": {"fraud_rate": 0.9}}, "outside the allowed range"),
        ({"scenario": "app_scam_mules", "options": {"fraud_rate": -1}}, "outside the allowed range"),
        ({"scenario": "app_scam_mules", "options": {"horizon_days": 3}}, "outside"),
        ({"scenario": "app_scam_mules", "options": {"seed": 3}}, "not tunable"),
        ({"scenario": "app_scam_mules", "options": {"label_specs": {}}}, "not tunable"),
        ({"scenario": "app_scam_mules", "options": {"fraud_rate": "high"}}, "finite number"),
        ({"scenario": "app_scam_mules", "options": {"fraud_rate": float("nan")}}, "finite number"),
        ({"scenario": "app_scam_mules", "options": {"fraud_rate": True}}, "finite number"),
        ({"scenario": "app_scam_mules", "options": [1]}, "options must be an object"),
        ({"scenario": "app_scam_mules", "extra": 1}, "unknown keys"),
        ({"scenario": "app_scam_mules", "options": {"fraud_blend_skilled": 0.1, "fraud_blend_sloppy": 0.5}}, "at least"),
    ],
)
def test_bad_proposals_are_refused_with_a_reason(raw, needle):
    p, problems = validate_scenario(raw, SCEN)
    assert p is None and any(needle in x for x in problems)


def test_default_scenario_list_comes_from_the_simulator():
    p, problems = validate_scenario({"scenario": next(iter(list_scenarios()))})
    assert problems == [] and p is not None


def test_signal_auc_detects_a_leaky_column():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    df = pd.DataFrame({"is_fraud": y, "leaky": y * 10 + rng.normal(0, 0.1, 4000), "noise": rng.normal(size=4000),
                       "account_id": rng.integers(0, 9, 4000)})  # fmt: skip
    a = signal_aucs(df)
    assert a["leaky"] >= AUC_CEILING and a["noise"] < 0.6 and "account_id" not in a and "is_fraud" not in a


def test_render_case_applies_guards_and_a_leaky_world_is_refused(monkeypatch):
    good = render_case(ScenarioProposal("cnp_card_testing", {"label_maturity_days": 45}), n_events=15_000)
    assert good.accepted and good.problems == [] and good.guards.passed.all() and len(good.frame) == 15_000
    import fraudkernel.algogen.scenarios as sc

    real = sc.make

    def leaky(*a, **k):
        d = real(*a, **k)
        d["tell"] = d["is_fraud"] * 5.0 + np.random.default_rng(0).normal(0, 0.01, len(d))
        return d

    monkeypatch.setattr(sc, "make", leaky)
    bad = render_case(ScenarioProposal("cnp_card_testing", {}), n_events=15_000)
    assert not bad.accepted and any("single-signal AUC" in p for p in bad.problems)


def test_render_case_refuses_a_world_with_too_few_fraud_events():
    r = render_case(ScenarioProposal("cnp_card_testing", {"fraud_rate": 0.0005}), n_events=2_000)
    assert not r.accepted and any("enough fraud" in p for p in r.problems)


def test_shipped_cassette_cases_validate_and_render():
    client = LLMClient.replay(CASSETTES["r3"])
    for text in DEMO_CASES.values():
        raw = propose_scenario(client, text)
        p, problems = validate_scenario(raw)
        assert problems == [], problems
        assert render_case(p, n_events=15_000).accepted
    assert client.calls == 0


def test_prompt_contains_the_case_the_ranges_and_the_scenarios():
    pr = scenario_prompt("CASE TEXT HERE", SCEN)
    assert "CASE TEXT HERE" in pr and "fraud_rate" in pr and "app_scam_mules" in pr
