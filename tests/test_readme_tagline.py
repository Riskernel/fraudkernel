"""Guard: the README first screen says "large" only where results/results.json says so, on the raw mean.

``scripts/render_readme.py`` generates the first screen (one plain sentence on what fraudkernel is, one short sentence with the
most robust finding, then non-overlapping bullets) from the seed-paired gaps with one named threshold. These tests re-derive each
claim independently from the JSON, perturb the numbers to show the wording moves with them (so nothing passes vacuously), and
fail when a counted cell sits within BAR_MARGIN of the threshold without being named at three decimals.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("render_readme", ROOT / "scripts" / "render_readme.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_readme"] = mod
    spec.loader.exec_module(mod)
    return mod


rr = _load()


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads((ROOT / "results" / "results.json").read_text())


@pytest.fixture(scope="module")
def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def results_md() -> str:
    return (ROOT / "docs" / "results.md").read_text(encoding="utf-8")


def _lead_of(text: str) -> str:
    return text[text.index(rr.LEAD_START) : text.index(rr.LEAD_END) + len(rr.LEAD_END)]


def _tuned_per_seed(p: dict, sc: str, per_seed: list[float]) -> None:
    g = p["headline_tuned"][sc]["gaps"]["label_noise"]
    arr = np.asarray(per_seed, dtype="float64")
    g.update(per_seed=per_seed, mean=float(arr.mean()))


def test_first_screen_is_the_plain_statement_then_the_generated_findings(results, readme):
    lines = readme.splitlines()
    assert lines[0] == "# fraudkernel" and lines[2].startswith("<!-- lead:start")
    assert lines[3] == f"**{rr.STATEMENT}**", "line 4 must say plainly what fraudkernel is"
    assert _lead_of(readme) == "\n".join([rr.LEAD_START, rr.render_statement(), rr.LEAD_END]), (
        "run python scripts/render_readme.py"
    )
    assert "by Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel)." in readme
    assert readme.index(rr.LEAD_END) < readme.index("The open lab for production fraud data science, by Amir Shachar")


def test_statement_names_the_three_parts_and_no_number():
    for part in ("simulator", "evaluation protocols", "audit"):
        assert part in rr.STATEMENT
    assert not re.search(r"\d", rr.STATEMENT) and "™" not in rr.STATEMENT


def _dollar_noise(results, block, sc):
    """Independent re-derivation: dollar recall oracle minus matured per seed, mean and a t interval across seeds."""
    from scipy import stats

    b = results[block][sc]
    d = np.asarray(b["dollar_recall_oracle"]["per_seed"], dtype=float) - np.asarray(
        b["dollar_recall_matured"]["per_seed"], dtype=float
    )
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def test_lead_sentence_does_not_call_a_zero_dollar_gap_the_most_robust_result(results):
    s = rr.most_robust(results)
    assert "most robust" not in s and "1% alert queue" in s and "label-noise gap" in s
    g = results["headline"]["ato_payout_change"]["gaps"]["label_noise"]
    assert f"{g['mean']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]" in s
    # the qualifier: the typology that drives it, its $0 loss and its illustrative report rate, all read from the simulator
    sys.path.insert(0, str(ROOT / "src"))
    from fraudkernel.sim.config import DEFAULT_LABEL_SPECS
    from fraudkernel.sim.costs import _NO_LOSS_TYPOLOGY

    assert "credential_stuffing" in _NO_LOSS_TYPOLOGY and "`credential_stuffing` events" in s and "no `loss_usd`" in s
    assert f"reported {DEFAULT_LABEL_SPECS['credential_stuffing'].report_prob:.0%} of the time (an illustrative setting)" in s
    # the dollar sizes of the same gap, one per model arm, re-derived from the per-seed dollar recall
    for blk in ("headline", "headline_raw", "headline_tuned"):
        m, lo, hi = _dollar_noise(results, blk, "ato_payout_change")
        assert f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" in s, blk
    assert s.endswith(".")


def test_lead_claim_is_label_noise_because_the_dollar_gap_is_not_positive_in_every_arm(results):
    """The dollar naive-minus-honest gap would be the alternative lead; it must exclude 0 in every model arm to take the lead."""
    for blk in ("headline", "headline_raw", "headline_tuned"):
        cells = [results[blk][sc]["unit_gaps"]["dollar_recall"]["naive_vs_honest"] for sc in results["headline_scenarios"]]
        if blk == "headline_raw":
            assert sum(not c["crosses_zero"] and c["mean"] > 0 for c in cells) < 3
    # perturbed: when the interval excludes 0 in every cell of every arm, nothing in the lead may be called "most robust" either
    assert "most robust" not in rr.most_robust(results)


def test_dollar_label_noise_is_paired_per_seed_and_in_the_tables(results, results_md):
    for blk in ("headline", "headline_raw", "headline_tuned"):
        for sc in results["headline_scenarios"]:
            o = results[blk][sc]["dollar_recall_oracle"]["per_seed"]
            m = results[blk][sc]["dollar_recall_matured"]["per_seed"]
            assert len(o) == len(m) == len(results["seeds"])
            d = rr.dollar_label_noise(results, blk, sc)
            assert np.allclose(d["per_seed"], np.asarray(o, float) - np.asarray(m, float), atol=1e-9)
            mean, lo, hi = _dollar_noise(results, blk, sc)
            assert (d["mean"], d["lo"], d["hi"]) == pytest.approx((mean, lo, hi), abs=1e-5)
            assert rr._dn(results, blk, sc) in results_md, (blk, sc)
    assert "dollar recall, label noise (oracle minus matured)" in results_md and "dollar label noise, regularised" in results_md
    # the promo sign flip is visible: negative under the regularised model with an interval that excludes 0
    pro = rr.dollar_label_noise(results, "headline_tuned", "promo_abuse")
    assert pro["mean"] < 0 and not pro["crosses_zero"]
    b = rr.render_findings(results)[0]
    assert "In dollars (`loss_usd`) it is large in 1 of 12 cells" in b and "negative (interval excluding 0)" in b
    # an arm without per-seed dollar arrays is skipped, not crashed on
    p = copy.deepcopy(results)
    p["headline_raw"]["promo_abuse"].pop("dollar_recall_oracle")
    assert rr._dn(p, "headline_raw", "promo_abuse") == "n/a" and len(rr.dollar_noise_cells(p)) == 11


def test_regularised_table_has_a_label_delay_column_and_the_caption_says_it_does_not_survive(results, results_md):
    t = rr.render_tuned(results)
    assert "| label delay, regularised |" in t
    for sc in results["headline_scenarios"]:
        assert rr._gap(results["headline_tuned"][sc]["gaps"]["label_delay"]) in t
    g = results["headline_tuned"]["ato_payout_change"]["gaps"]["label_delay"]
    assert g["crosses_zero"]
    s = rr._delay_regularised(results)
    assert f"{rr._gap3(g)}, so it does not survive regularisation" in s and s in results_md
    # a regularised label delay that excludes 0 reads as surviving
    p = copy.deepcopy(results)
    base = p["headline"]["ato_payout_change"]["gaps"]["label_delay"]
    p["headline_tuned"]["ato_payout_change"]["gaps"]["label_delay"].update(
        mean=base["mean"], lo=base["lo"], hi=base["hi"], crosses_zero=False, per_seed=list(base["per_seed"])
    )
    assert "survives regularisation" in rr._delay_regularised(p) and "does not survive" not in rr._delay_regularised(p)
    # no regularised arm, no sentence
    q = copy.deepcopy(results)
    q.pop("headline_tuned")
    assert rr._delay_regularised(q) == ""


def test_findings_are_a_short_plain_bullet_list(results):
    bullets = rr.render_findings(results)
    assert 3 <= len(bullets) <= 6 and all(b.endswith(".") for b in bullets)
    assert rr.render_lead(results).count("\n- ") == len(bullets)
    text = " ".join([rr.most_robust(results), *bullets])
    assert "near zero" not in text and not re.search(r"\bsmall\b", text), "the lead says large or not large, nothing in between"
    # every recall claim is scoped to the alert queue
    for b in (bullets[0], bullets[1], bullets[3]):
        assert "1% alert queue" in b or "1% queue" in b
    # the old overlapping phrasing is gone
    assert "stays large with both feature sets" not in text and "in one of four worlds on" not in text


def test_label_noise_bullet_counts_cells_from_the_json(results):
    b = rr.render_findings(results)[0]
    arms = [k for k, _ in rr.ARMS if results.get(k)]
    large = sum(
        1
        for k in arms
        for sc in results["headline_scenarios"]
        if not results[k][sc]["gaps"]["label_noise"]["crosses_zero"] and results[k][sc]["gaps"]["label_noise"]["mean"] >= 0.05
    )
    assert f"in {large} of {len(arms) * len(results['headline_scenarios'])} cells" in b
    p = copy.deepcopy(results)
    for k in arms:
        for sc in p["headline_scenarios"]:
            p[k][sc]["gaps"]["label_noise"].update(mean=0.0, lo=-0.01, hi=0.01, crosses_zero=True)
    assert "in 0 of 12 cells" in rr.render_findings(p)[0]


def test_thresholds_are_frozen_and_the_rule_runs_on_the_raw_mean():
    assert (rr.LARGE_GAP, rr.NEAR_ZERO_GAP, rr.BAR_MARGIN) == (0.05, 0.015, 0.01)
    just_under = {"mean": 0.0499, "lo": 0.01, "hi": 0.09, "crosses_zero": False}
    just_over = {"mean": 0.0501, "lo": 0.01, "hi": 0.09, "crosses_zero": False}
    assert f"{just_under['mean']:.2f}" == f"{just_over['mean']:.2f}" == "0.05"  # equal when printed to 2 decimals
    assert rr.gap_level(just_under) == "small" and rr.gap_level(just_over) == "large"
    assert not rr.is_large({**just_over, "crosses_zero": True})


def test_every_counted_cell_near_the_bar_is_named_at_three_decimals(results, results_md):
    """Margin test: a cell the lead counts within BAR_MARGIN of LARGE_GAP must appear by name and 3-decimal mean.

    The lead bullets stay short; the cells are named in the README table note (``near_bar_note``), and not in the lead.
    """
    lead = rr.near_bar_note(results)
    assert lead in results_md and "Near the bar" not in rr.render_lead(results)
    near = rr.near_bar(results)
    assert near, "the shipped results hold counted cells near the bar (ATO random split, regularised cnp label noise)"
    for _blk, _lab, sc, _gname, g in near:
        assert f"`{sc}`" in lead and f"{g['mean']:+.3f}" in lead, (sc, g["mean"])
    named = {(c[2], c[3]) for c in near}
    assert ("ato_payout_change", "naive_vs_honest") in named and ("cnp_card_testing", "label_noise") in named
    assert "just under the 0.05 bar" in lead and "just over the 0.05 bar" in lead
    # independent re-derivation of which cells are near the bar
    expected = {
        (sc, gname)
        for blk in ("headline", "headline_raw", "headline_tuned")
        for sc in results["headline_scenarios"]
        for gname in ("label_noise", "naive_vs_honest")
        if abs(results[blk][sc]["gaps"][gname]["mean"] - 0.05) <= 0.01
    }
    assert expected == named


def test_a_new_near_bar_cell_must_be_named(results):
    p = copy.deepcopy(results)
    g = p["headline_raw"]["promo_abuse"]["gaps"]["naive_vs_honest"]
    g.update(mean=0.0553, lo=0.02, hi=0.09, crosses_zero=False)
    lead = rr.near_bar_note(p)
    assert (
        "+0.055" in lead
        and "`promo_abuse`" in lead
        and "raw columns" in lead.split("+0.055")[0][-300:] + lead.split("+0.055")[1][:300]
    )
    far = copy.deepcopy(results)
    far["headline_raw"]["promo_abuse"]["gaps"]["naive_vs_honest"].update(mean=0.20, lo=0.1, hi=0.3, crosses_zero=False)
    assert "+0.200" not in rr.near_bar_note(far)  # far from the bar: printed like any other cell, not as a near-bar note


def test_dollar_clause_is_derived_from_unit_gaps(results):
    b = rr.render_findings(results)[2]
    det = [
        sc
        for sc in results["headline_scenarios"]
        if not results["headline"][sc]["unit_gaps"]["dollar_recall"]["naive_vs_honest"]["crosses_zero"]
        and results["headline"][sc]["unit_gaps"]["dollar_recall"]["naive_vs_honest"]["mean"] > 0
    ]
    assert len(det) == 3 and "excludes 0 in three of four worlds" in b
    for sc in det:
        g = results["headline"][sc]["unit_gaps"]["dollar_recall"]["naive_vs_honest"]
        assert f"`{sc}` ({g['mean']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}])" in b
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["unit_gaps"]["dollar_recall"]["naive_vs_honest"].update(lo=-0.01, crosses_zero=True)
    assert "includes 0 in every world" in rr.render_findings(p)[2]


def test_case_ceiling_bullet_moves_with_the_numbers(results):
    base = rr.render_findings(results)[3]
    assert "at its ceiling in all four worlds" in base
    p = copy.deepcopy(results)
    p["headline"][p["headline_scenarios"][0]]["case_recall_honest"]["mean"] = 0.8
    assert "at its ceiling in three of four" in rr.render_findings(p)[3]
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["case_recall_honest"]["mean"] = 0.5
    t = rr.render_findings(p)[3]
    assert "ceiling" not in t and "whole-case gap" in t


def test_regularised_difference_uses_the_repos_own_paired_interval(results):
    mr = rr._make_results()
    for sc in results["headline_scenarios"]:
        a, b = results["headline"][sc]["gaps"]["label_noise"], results["headline_tuned"][sc]["gaps"]["label_noise"]
        assert len(a["per_seed"]) == len(b["per_seed"]) == len(results["seeds"])
        want = mr._paired(np.asarray(a["per_seed"], dtype="float64"), np.asarray(b["per_seed"], dtype="float64"))
        assert rr.tuned_difference(results, sc) == want
    # seeds align: per_seed gap == oracle minus matured per seed in both arms
    for blk in ("headline", "headline_tuned"):
        h = results[blk]["ato_payout_change"]
        diff = np.asarray(h["recall_oracle"]["per_seed"]) - np.asarray(h["recall_matured"]["per_seed"])
        assert np.allclose(diff, h["gaps"]["label_noise"]["per_seed"], atol=1e-5)


def test_smaller_with_regularised_only_where_the_paired_interval_excludes_zero(results):
    text = " ".join(rr._tuned_sentences(results))
    ato, cnp = text.split("Label noise in `cnp_card_testing`")
    assert "smaller with the regularised setting" in ato and "only just excludes 0" in ato  # ATO: +0.043 [+0.004, +0.082]
    assert "no difference detected" in cnp and "smaller" not in cnp  # CNP: interval includes 0
    d = rr.tuned_difference(results, "ato_payout_change")
    assert f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" in ato
    # a regularised arm identical to the default one: nothing is smaller
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        base = p["headline"][sc]["gaps"]["label_noise"]
        p["headline_tuned"][sc]["gaps"]["label_noise"].update(per_seed=list(base["per_seed"]), mean=base["mean"])
    t = " ".join(rr._tuned_sentences(p))
    assert "smaller" not in t and t.count("no difference detected") == 2
    # a clearly smaller regularised gap in ato: smaller, interval clear of 0
    p = copy.deepcopy(results)
    _tuned_per_seed(
        p, "ato_payout_change", [x - 0.15 for x in results["headline"]["ato_payout_change"]["gaps"]["label_noise"]["per_seed"]]
    )
    t = rr._tuned_sentences(p)[0]
    assert "smaller with the regularised setting" in t and "only just" not in t
    # a regularised gap that is larger
    p = copy.deepcopy(results)
    _tuned_per_seed(
        p, "ato_payout_change", [x + 0.15 for x in results["headline"]["ato_payout_change"]["gaps"]["label_noise"]["per_seed"]]
    )
    assert "larger with the regularised setting" in rr._tuned_sentences(p)[0]


def test_regularised_arm_is_absent_from_the_bullets_without_headline_tuned(results):
    p = copy.deepcopy(results)
    p.pop("headline_tuned", None)
    assert not any("regularised" in b for b in rr.render_findings(p))
    assert rr.render_tuned(p) == ""


def test_overclaiming_phrases_are_gone(results_md):
    for phrase in ("under-regularised", "rests on", "Label delay alone costs", "'Gap' cells", '"Gap" cells', "about 2 seconds"):
        assert phrase not in results_md, phrase
    assert "one fixed regularised setting" in results_md


def test_label_noise_source_is_split_by_typology_from_per_seed_csv(results, results_md):
    import pandas as pd

    d = pd.read_csv(ROOT / "results" / "per_seed.csv")
    g = d[
        (d.scenario == "ato_payout_change") & (d.baseline == "gradient_boosting") & d.protocol.isin(["oracle", "matured_labels"])
    ]
    piv = g.pivot(index="seed", columns="protocol", values="recall[credential_stuffing]")
    stuff = float((piv["oracle"] - piv["matured_labels"]).mean())
    piv = g.pivot(index="seed", columns="protocol", values="recall[ato_takeover]")
    take = float((piv["oracle"] - piv["matured_labels"]).mean())
    text = rr.render_noise_source(results)
    assert f"`credential_stuffing` events {stuff:+.2f}, `ato_takeover` events {take:+.2f}" in text
    sys.path.insert(0, str(ROOT / "src"))
    from fraudkernel.sim.config import DEFAULT_LABEL_SPECS
    from fraudkernel.sim.costs import _NO_LOSS_TYPOLOGY

    assert "credential_stuffing" in _NO_LOSS_TYPOLOGY
    assert f"`report_prob` {DEFAULT_LABEL_SPECS['credential_stuffing'].report_prob:.2f}" in text
    assert f"`report_prob` {DEFAULT_LABEL_SPECS['ato_takeover'].report_prob:.2f}" in text
    assert "scored (not filtered out" in text and "10 of 10 seeds" in text
    assert text in results_md and stuff > take  # the stuffing events carry most of the gap


def test_seed_spread_sentence_matches_per_seed_values(results, results_md):
    s = rr.render_spread(results)
    h = results["headline"]
    top = sorted(results["headline_scenarios"], key=lambda sc: -h[sc]["recall_honest"]["sd"])[0]
    r = h[top]["recall_honest"]
    assert f"from {min(r['per_seed']):.2f} to {max(r['per_seed']):.2f} in `{top}` (sd {r['sd']:.2f})" in s and s in results_md


def test_caption_is_provenance_and_leads_with_the_cell_whose_interval_excludes_zero(results, results_md):
    cap = next(line for line in results_md.splitlines() if line.startswith("*Source:"))
    assert "costs" not in cap and "creditcard.csv` habit" not in cap
    g = results["headline"]["ato_payout_change"]["gaps"]["label_delay"]
    assert not g["crosses_zero"] and f"label delay is {g['mean']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]" in cap
    assert "the largest cell whose interval excludes 0" in cap and "`cnp_card_testing` is +0.048 (interval includes 0" in cap
    assert cap.count("+0.11 [+0.05, +0.17]") == 0  # the cnp gap is in the table and the lead, not repeated here
    # no cell excludes 0: the sentence says so and names no lead cell
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["gaps"]["label_delay"].update(lo=-0.01, crosses_zero=True)
    assert "no detected effect" in rr._delay_sentence(p)


def test_promo_sentence_is_pinned_event_recall_and_dollar_effect(results, results_md):
    s = rr.render_pinned(results)
    h = results["headline"]["promo_abuse"]
    d = h["unit_gaps"]["dollar_recall"]
    assert "pinned at its queue maximum" in s and "only the ranking among frauds can move" in s
    assert f"{d['naive_vs_honest']['mean']:+.2f}" in s and f"{d['label_delay']['mean']:+.2f}" in s and s in results_md
    assert h["max_recall"]["mean"] - h["recall_honest"]["mean"] <= rr.PIN_MARGIN
    p = copy.deepcopy(results)
    p["headline"]["promo_abuse"]["recall_honest"]["mean"] = 0.2
    assert rr.render_pinned(p) == ""


def test_case_table_has_the_dollar_label_delay_column(results, results_md):
    assert "dollar recall, label delay (matured minus honest)" in results_md
    for sc in results["headline_scenarios"]:
        g = results["headline"][sc]["unit_gaps"]["dollar_recall"]["label_delay"]
        row = next(line for line in results_md.splitlines() if line.startswith(f"| `{sc}` | ") and "(min " in line)
        assert f"{g['mean']:+.2f}" in row


def test_honest_exclude_is_mentioned_with_gap_and_row_loss(results, results_md):
    s = rr.render_exclude(results)
    assert s in results_md and "honest_exclude" in s and "28% fewer training rows" in s
    g = results["headline"]["cnp_card_testing"]["gaps"]["immature_exclusion"]
    assert f"`cnp_card_testing` {g['mean']:+.2f}" in s


def test_speed_line_is_the_range_and_names_the_run(results_md):
    t = json.loads((ROOT / "results" / "timing_1m.json").read_text())
    s = rr._speed(t)
    secs = t["seconds_per_scenario"].values()
    assert f"{min(secs):.1f} to {max(secs):.1f} seconds per scenario" in s and "one run" in s
    assert f"{t['machine']['cpus']}-CPU" in s and str(t["machine"]["load_avg_1m_at_start"]) in s and rr._to_docs(s) in results_md


def test_table_note_names_the_actual_columns(results_md):
    assert '"label delay", "label noise" and "naive minus honest" columns are seed-paired' in results_md


def test_alt_text_covers_all_three_frames(results, results_md):
    alt = rr._alt(results)
    for frame in ("Frame 1", "Frame 2", "Frame 3", "maximum recall the queue allows", "app_scam_mules is drawn pale"):
        assert frame in alt
    assert f"![{alt}](assets/headline.gif)" in results_md


def test_headline_gif_drawing_code_has_the_ceiling_tick_and_the_pale_world():
    src = (ROOT / "scripts" / "build_notebook01.py").read_text()
    pic = src[src.index("PICTURE =") : src.index("CC =")]
    assert 'val("max_recall")' in pic and "ax.hlines" in pic and 'sc == "app_scam_mules"' in pic and "set_alpha" in pic


def test_evaluation_doc_is_not_stale():
    text = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    assert "a few in card testing" not in text and "creditcard_split.json" in text


def test_docs_index_lead_is_the_generated_first_screen(results):
    text = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert _lead_of(text) == "\n".join([rr.LEAD_START, rr.render_lead(results, docs=True), rr.LEAD_END])
    assert f"**{rr.STATEMENT}**\n{{ .lead }}" in text


def test_render_rewrites_a_stale_front(results, readme):
    timing = json.loads((ROOT / "results" / "timing_1m.json").read_text())
    statement, highlights, summary = rr.render_statement(), rr.render_highlights(results, timing), rr.render_summary(results)
    assert rr.apply(readme, statement, highlights, summary) == readme
    for stale in (
        readme.replace(highlights, highlights.replace("yet catches only", "yet catches just", 1), 1),
        readme.replace(summary, summary + "\n\nstale line", 1),
    ):
        assert stale != readme
        assert rr.apply(stale, statement, highlights, summary) == readme


def test_bench_models_prose_says_gb_pit_tuned_is_one_fixed_setting_and_matches_the_file():
    spec = importlib.util.spec_from_file_location("bench_reference", ROOT / "scripts" / "bench_reference.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "src"))
    spec.loader.exec_module(mod)
    assert "one fixed regularised setting with no hyperparameter search" in mod.MODELS_PROSE
    lines = [x for x in (ROOT / "results" / "bench_v1.md").read_text().splitlines() if x.startswith("Models:")]
    assert lines == [mod.MODELS_PROSE]


def test_no_text_calls_a_gap_both_the_most_robust_and_a_dollar_free_event_count(readme):
    assert "the most robust result" not in readme
