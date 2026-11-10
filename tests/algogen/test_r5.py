"""R5 (class (a), held): the sentence check, the evidence rows, and an offline replay from the cassette."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from fraudkernel.algogen import LLMClient
from fraudkernel.algogen.demo import CASSETTES, DEMO_CATEGORY_NAMES, demo_frame
from fraudkernel.algogen.r5 import (
    REASON_NO_CITATION,
    REASON_NOT_IN_ROWS,
    REASON_UNKNOWN_ROW,
    REASON_UNREADABLE,
    WITHHELD_COLUMNS,
    Evidence,
    R5Config,
    build_evidence,
    check_narrative,
    check_sentence,
    flag_cases,
    llm_narrator,
    run_r5,
    scripted_bad_narrator,
    split_sentences,
    template_narrator,
    tokenize,
)

CRED_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY")


def hand_evidence() -> Evidence:
    rows = {
        "E0": "case acct:13 | events 9 | first 2025-01-06 22:05 | last 2025-01-08 02:42 | total amount $412.00 | devices 2",
        "E1": "evt:1 | 2025-01-06 22:05 | acct:13 | dev:839 | ip:300 | cp:43 | purchase | $130.50 | 12.5 | 0.873",
        "E2": "evt:2 | 2025-01-07 03:10 | acct:13 | dev:840 | ip:301 | cp:44 | purchase | $44.00 | 3.2 | -0.895",
    }
    return Evidence(
        "acct:13",
        pd.DataFrame({"text": rows}),
        {k: frozenset(tokenize(v)) for k, v in rows.items()},
        "row | text",
        tuple(f"{k} | {v}" for k, v in rows.items()),
    )


# ---------------------------------------------------------------- tokenizer and splitter
def test_tokenizer_reads_ids_dates_times_and_numbers():
    toks = tokenize("$1,234.50 on 2025-01-06 22:05:31 by dev:0839")
    assert set(toks) == {"ent:dev:839", "date:2025-01-06", "time:22:05", "num:1234.5"}


@pytest.mark.parametrize("text", ["$130.50", "130.5", "130.50 USD", "USD 130.5"])
def test_amount_forms_normalize_to_one_token(text):
    assert tokenize(text) == ["num:130.5"]


def test_no_rounding_tolerance():
    assert tokenize("$130") == ["num:130"]
    assert tokenize("$130") != tokenize("$130.50")


def test_unicode_is_normalized():
    assert tokenize("１２０") == ["num:120"]  # fullwidth digits
    assert tokenize("1 234") == ["num:1", "num:234"]  # NBSP is a plain space
    assert tokenize("score −0.895") == ["num:-0.895"]  # U+2212 minus
    assert tokenize("2025–01–06") == ["date:2025-01-06"]  # en dash inside a date


@pytest.mark.parametrize("text", ["1.2k", "3DS", "1st", "see E3 here", "rows [E1-E3]"])
def test_unreadable_number_forms(text):
    assert "bad:number" in tokenize(text)


@pytest.mark.parametrize("text", ["January 6", "6 Jan", "1/6/2025", "2025-02-30"])
def test_non_iso_and_impossible_dates_are_unreadable(text):
    assert tokenize(text) == ["bad:date"]


def test_splitter_keeps_decimals_attaches_trailing_citation_and_strips_markers():
    assert split_sentences("The amount was $130.50 at 22:05 [E1].") == ["The amount was $130.50 at 22:05 [E1]."]
    assert split_sentences("The amount was $130.50. [E3]\nNext one [E1].") == [
        "The amount was $130.50. [E3]",
        "Next one [E1].",
    ]
    assert split_sentences("- First [E1].\n2) Second [E2].\n\n") == ["First [E1].", "Second [E2]."]


# ---------------------------------------------------------------- grounding, adversarial
def test_hallucinated_amount_is_rejected():
    c = check_sentence("A charge of $999.99 appears [E1].", hand_evidence())
    assert not c.kept and c.reason == REASON_NOT_IN_ROWS and c.offending == ("num:999.99",)


def test_wrong_date_is_rejected():
    c = check_sentence("It happened on 2025-01-07 [E1].", hand_evidence())
    assert not c.kept and c.reason == REASON_NOT_IN_ROWS and c.offending == ("date:2025-01-07",)


def test_wrong_entity_is_rejected():
    c = check_sentence("It used dev:900 [E1].", hand_evidence())
    assert not c.kept and c.offending == ("ent:dev:900",)


def test_right_fact_wrong_citation_is_rejected_and_diagnosed():
    c = check_sentence("The amount was $44.00 [E1].", hand_evidence())
    assert not c.kept and c.reason == REASON_NOT_IN_ROWS and c.found_in_uncited == ("E2",)


def test_citing_a_row_that_does_not_exist_is_rejected():
    c = check_sentence("The amount was $130.50 [E99].", hand_evidence())
    assert not c.kept and c.reason == REASON_UNKNOWN_ROW


def test_uncited_sentence_is_rejected_even_without_numbers():
    c = check_sentence("The activity looks unusual.", hand_evidence())
    assert not c.kept and c.reason == REASON_NO_CITATION


def test_unreadable_form_is_rejected():
    c = check_sentence("It was worth about 1.2k [E1].", hand_evidence())
    assert not c.kept and c.reason == REASON_UNREADABLE


def test_correct_multi_row_sentence_is_kept():
    c = check_sentence("They paid $130.50 and then $44.00 on dev:839 and dev:840 [E1, E2].", hand_evidence())
    assert c.kept and c.reason == "" and c.cited == ("E1", "E2")


def test_known_gap_number_words_are_not_checked():
    assert check_sentence("There were seven attempts [E1].", hand_evidence()).kept


def test_known_gap_a_coincidental_number_in_the_cited_rows_passes():
    # 130.5 is E1's amount; here it is claimed as a distance, and the check cannot tell
    assert check_sentence("The distance was 130.5 km [E1].", hand_evidence()).kept


def test_rejected_sentences_are_dropped_from_the_published_text_and_never_rewritten():
    nc = check_narrative("Right: $130.50 [E1]. Wrong: $5.55 [E1].", hand_evidence(), "x")
    assert nc.published == "Right: $130.50 [E1]." and (nc.n_kept, nc.n_rejected) == (1, 1)


# ---------------------------------------------------------------- evidence
@pytest.fixture(scope="module")
def world():
    return demo_frame()


@pytest.fixture(scope="module")
def evidence(world):
    cfg = R5Config()
    return [build_evidence(world, c, cfg, category_names=DEMO_CATEGORY_NAMES) for c in flag_cases(world, cfg)]


def test_withheld_columns_never_appear(world, evidence):
    for ev in evidence:
        text = ev.table_text()
        assert not [c for c in WITHHELD_COLUMNS if re.search(rf"\b{c}\b", text)]
        rows = world[world.account_id == int(ev.case_key.split(":")[1])]
        assert not [t for t in rows["typology"].astype(str).unique() if t != "legit" and t in text]


def test_flagging_and_evidence_are_deterministic(world):
    cfg = R5Config()
    a, b = flag_cases(world, cfg), flag_cases(world, cfg)
    assert a == b and len(a) == cfg.n_cases
    assert build_evidence(world, a[0], cfg).table_text() == build_evidence(world, a[0], cfg).table_text()


def test_category_column_is_dropped_without_names(world):
    ev = build_evidence(world, flag_cases(world)[0])
    assert "category" not in ev.table.columns


def test_template_narrator_keeps_every_sentence(evidence):
    for ev in evidence:
        nc = check_narrative(template_narrator(ev), ev, "template")
        assert len(nc.sentences) == 4 and nc.n_kept == 4, [s.reason for s in nc.sentences]


def test_scripted_bad_narrator_is_caught_defect_by_defect(evidence):
    want = [
        "", REASON_NOT_IN_ROWS, REASON_NOT_IN_ROWS, REASON_NOT_IN_ROWS, REASON_NOT_IN_ROWS, REASON_NO_CITATION,
        REASON_UNREADABLE, REASON_UNREADABLE,
    ]  # fmt: skip
    for ev in evidence:
        nc = check_narrative(scripted_bad_narrator(ev), ev, "bad")
        assert [s.index for s in nc.sentences if s.kept] == [0]
        assert [s.reason for s in nc.sentences] == want


# ---------------------------------------------------------------- replay
def test_replay_needs_no_key_and_no_network(world, monkeypatch):
    for k in CRED_VARS:
        monkeypatch.delenv(k, raising=False)
    sources: list[str] = []
    client = LLMClient.replay(CASSETTES["r5"])
    real = client.complete

    def spy(*a, **kw):
        r = real(*a, **kw)
        sources.append(r.source)
        return r

    client.complete = spy  # type: ignore[method-assign]
    narrators = {"llm": llm_narrator(client), "template": template_narrator, "scripted_bad": scripted_bad_narrator}
    first = run_r5(world, narrators, R5Config(), category_names=DEMO_CATEGORY_NAMES)
    second = run_r5(world, narrators, R5Config(), category_names=DEMO_CATEGORY_NAMES)
    assert client.calls == 0 and client.spent_usd == 0.0
    assert sources and set(sources) == {"cassette"}
    pd.testing.assert_frame_equal(first.summary, second.summary)
    pd.testing.assert_frame_equal(first.audit, second.audit)
