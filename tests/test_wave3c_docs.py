"""The numbers wave 3c put into docs/bench.md and docs/design.md come from committed outputs that these tests recompute."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(name: str) -> dict:
    return json.loads((ROOT / "docs" / "assets" / name).read_text())


def test_ato_monetary_medians_reproduce_and_explain_the_zero_medians():
    stored = _load("ato_monetary_medians.json")
    assert _script("ato_monetary_medians").measure(stored["n_events"], stored["seed"]) == stored
    facts = json.loads((ROOT / "results" / "stylized_facts.json").read_text())["simulator"]["ato_payout_change"]
    # the published all-events medians are 0 because most events carry no amount; the monetary medians are not
    assert facts["legit_amount"]["p50"] == stored["legit"]["median_all_events"] == 0.0
    assert facts["fraud_amount"]["p50"] == stored["fraud"]["median_all_events"] == 0.0
    assert stored["legit"]["median_monetary"] > 0 and stored["fraud"]["median_monetary"] > 0
    assert stored["legit"]["share_monetary"] < 0.5 and stored["fraud"]["share_monetary"] < 0.5
    design = (ROOT / "docs" / "design.md").read_text()
    assert f"{stored['legit']['median_monetary']:.2f} USD for legitimate" in design
    assert f"{stored['fraud']['median_monetary']:.2f} USD for fraud" in design


def test_hand_rules_diagnostic_reproduces_and_matches_the_bench_text():
    stored = _load("hand_rules_cnp.json")
    assert _script("hand_rules_diagnostic").measure(stored["n_events"], stored["seed"]) == stored
    assert stored["any_entity_velocity_share"]["legit"] > 0.05  # a busy merchant trips the rule for ordinary customers
    assert (
        stored["velocity_share_legit"]["counterparty_id_cnt_1h"] > 10 * stored["velocity_share_legit"]["device_id_cnt_1h"] + 0.05
    )
    assert stored["recall_at_1pct"] < 0.02
    bench = (ROOT / "docs" / "bench.md").read_text()
    assert f"{stored['velocity_share_legit']['counterparty_id_cnt_1h']:.1%} of legitimate rows" in bench


def test_promo_oracle_note_quotes_results_json_and_the_committed_check():
    res = json.loads((ROOT / "results" / "results.json").read_text())["headline"]["promo_abuse"]
    o, h = res["case_within_1h_oracle"], res["case_within_1h_honest"]
    # systematic: lower in every seed, not an outlier
    assert all(a < b for a, b in zip(o["per_seed"], h["per_seed"], strict=True))
    assert (max(o["per_seed"]), min(h["per_seed"])) == pytest.approx((0.076923, 0.161616))
    design = (ROOT / "docs" / "design.md").read_text()
    assert f"{o['mean']:.3f} [{o['lo']:.3f}, {o['hi']:.3f}]" in design
    assert f"{h['mean']:.3f} [{h['lo']:.3f}, {h['hi']:.3f}]" in design
    chk = _load("promo_oracle_timing.json")["protocols"]
    # same test rows for every protocol; the oracle alerts only fraud and every case is alerted
    assert len({p["test_rows"] for p in chk.values()}) == 1 and len({p["fraud_events"] for p in chk.values()}) == 1
    assert chk["oracle"]["alerts_on_fraud"] == chk["oracle"]["alerts"] < chk["oracle"]["fraud_events"]
    assert chk["oracle"]["share_within_1h"] < chk["honest_time"]["share_within_1h"]
    assert all(p["share_cases_alerted"] == 1.0 for p in chk.values())
    assert chk["oracle"]["mean_score_later_events_of_case"] > chk["oracle"]["mean_score_first_event_of_case"]


def test_mule_hop_facts_in_design_text_match_the_generator():
    design = (ROOT / "docs" / "design.md").read_text()
    app = (ROOT / "src/fraudkernel/sim/scenarios/app.py").read_text()
    cfg = (ROOT / "src/fraudkernel/sim/config.py").read_text()
    real = (ROOT / "src/fraudkernel/sim/realism.py").read_text()
    assert "np.log(4 * 3600.0), 1.2" in app and "0.985 ** (hpos + 1)" in app and "rng.uniform(0.97, 1.0, nh)" in app
    assert "fraud_blend_skilled: float = 0.80" in cfg and "fraud_blend_sloppy: float = 0.10" in cfg
    assert "fraud_skilled_rate: float = 0.40" in cfg
    keep = real[real.index("_KEEP_AMOUNT = ") : real.index("# (the last three")]
    assert "mule_hop" not in keep and "app_scam_payment" not in keep
    assert "minutes apart,\n  each hop keeping a small skim" not in design
    assert "median of 4 hours" in design and "98.5%" in design
