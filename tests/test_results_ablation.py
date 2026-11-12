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
            for base, gap, honest in ((mr.HEADLINE_BASELINE, 0.20, 0.50), (st.ABLATION_BASELINE, 0.05, 0.60 + 0.01 * seed)):
                for proto, rec in (("honest_time", honest), ("naive_random", honest + gap + 0.01 * seed)):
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
    # both honest rows, their seed-paired difference (without minus full) and the sign count
    assert abs(c["honest_full"]["mean"] - 0.50) < 1e-6 and abs(c["honest_without_known_fraud"]["mean"] - 0.61) < 1e-6
    assert abs(c["honest_without_known_fraud"]["sd"] - 0.01) < 1e-6
    ch = c["honest_change"]
    assert abs(ch["mean"] - 0.11) < 1e-6 and ch["n_positive"] == 3 and ch["n_negative"] == 0 and not ch["crosses_zero"]
    assert ch["lo"] is not None and ch["lo"] < ch["mean"] < ch["hi"] and ch["n_seeds"] == 3
    # the gap intervals of both models are there too
    assert all(k in c["full"] and k in c["without_known_fraud"] for k in ("lo", "hi", "n_positive", "crosses_zero"))
    assert "naive_vs_honest_dollar_recall" in ab["scenarios"]["cnp_card_testing"]


def test_ablation_is_empty_without_ablation_rows_and_the_readme_sentence_follows_it():
    ps = _per_seed()
    assert mr.ablation(ps[ps.baseline != st.ABLATION_BASELINE], 0.01)["scenarios"] == {}
    assert rr.render_ablation({"headline_scenarios": mr.HEADLINE_SCENARIOS}) == ""
    res = {"headline_scenarios": mr.HEADLINE_SCENARIOS, "budget": 0.01, "ablation_no_known_fraud": mr.ablation(ps, 0.01)}
    text = rr.render_ablation(res)
    row = next(ln for ln in text.splitlines() if ln.startswith("| `cnp_card_testing`"))
    # honest full, honest without, paired change, gap full, gap without
    assert "0.50 ± 0.00" in row and "0.61 ± 0.01" in row and "+0.11 [" in row and "+0.21 [" in row and "+0.06 [" in row
    assert "3 of 3 seeds positive" in row
    assert "We have not isolated why; one candidate: at training time the counts near the cutoff miss labels" in text
    assert "primary anchor" in text and "makes the random-split gap larger" in text
    # an old results.json without the paired honest change still renders (n/a), and no gap-larger claim without evidence
    for sc in res["ablation_no_known_fraud"]["scenarios"].values():
        for cell in sc.values():
            cell.pop("honest_change", None)
            cell["drop_in_gap"].update(mean=0.0, crosses_zero=True)
    old = rr.render_ablation(res)
    assert "n/a" in old and "makes the random-split gap larger" not in old
    assert "does not detectably change the random-split gap" in old


def test_ablation_model_drops_only_the_known_fraud_columns():
    model = st._ablation_model()()
    X = pd.DataFrame({"amount": [1.0, 2.0], "account_id_known_fraud": [0.0, 1.0], "account_id_n_prior": [3.0, 4.0]})
    assert list(model._without_known_fraud(X).columns) == ["amount", "account_id_n_prior"]
