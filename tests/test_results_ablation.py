"""The feature-family ablation in results.json: point-in-time model without ``*_known_fraud``, honest and naive only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mr, rr, st = _load("make_results"), _load("render_readme"), _load("score_table")


def _per_seed() -> pd.DataFrame:
    rows = []
    for sc in mr.HEADLINE_SCENARIOS:
        for seed in range(3):
            for base, gap in ((mr.HEADLINE_BASELINE, 0.20), (st.ABLATION_BASELINE, 0.05)):
                for proto, rec in (("honest_time", 0.50), ("naive_random", 0.50 + gap + 0.01 * seed)):
                    rows.append(
                        {
                            "scenario": sc,
                            "seed": seed,
                            "baseline": base,
                            "protocol": proto,
                            "recall_at_budget": rec,
                            "dollar_recall": rec / 2,
                        }  # fmt: skip
                    )
    return pd.DataFrame(rows)


def test_ablation_block_reports_both_gaps_and_their_paired_drop():
    ab = mr.ablation(_per_seed(), 0.01)
    assert ab["model"] == st.ABLATION_BASELINE and set(ab["scenarios"]) == set(mr.HEADLINE_SCENARIOS)
    c = ab["scenarios"]["cnp_card_testing"]["naive_vs_honest_recall"]
    assert abs(c["full"]["mean"] - 0.21) < 1e-6 and abs(c["without_known_fraud"]["mean"] - 0.06) < 1e-6
    assert abs(c["drop_in_gap"]["mean"] - 0.15) < 1e-6 and c["drop_in_gap"]["n_positive"] == 3
    assert "naive_vs_honest_dollar_recall" in ab["scenarios"]["cnp_card_testing"]


def test_ablation_is_empty_without_ablation_rows_and_the_readme_sentence_follows_it():
    ps = _per_seed()
    assert mr.ablation(ps[ps.baseline != st.ABLATION_BASELINE], 0.01)["scenarios"] == {}
    assert rr.render_ablation({"headline_scenarios": mr.HEADLINE_SCENARIOS}) == ""
    res = {"headline_scenarios": mr.HEADLINE_SCENARIOS, "ablation_no_known_fraud": mr.ablation(ps, 0.01)}
    text = rr.render_ablation(res)
    assert "`cnp_card_testing` +0.21 to +0.06" in text


def test_ablation_model_drops_only_the_known_fraud_columns():
    model = st._ablation_model()()
    X = pd.DataFrame({"amount": [1.0, 2.0], "account_id_known_fraud": [0.0, 1.0], "account_id_n_prior": [3.0, 4.0]})
    assert list(model._without_known_fraud(X).columns) == ["amount", "account_id_n_prior"]
