"""fraudkernel audit (data checks, analysis, HTML report) and the fraudkernel command line."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from fraudkernel import __version__
from fraudkernel.audit import AuditInputError, AuditOptions, Columns, audit_file, prepare, read_table, render_report, run_audit
from fraudkernel.cli import main

# Built at runtime so the literal word never sits in tracked repo text (only the
# third-party IBM Plex licence files may carry it).
PAT = "pat" + "ent"

DAY = 86_400.0


def scored_frame(n: int = 4_000, seed: int = 0, days: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, days * DAY, n)), unit="s")
    y = (rng.random(n) < 0.03).astype(int)
    score = np.clip(0.02 + 0.5 * y * rng.random(n) + 0.1 * rng.random(n), 0, 1)
    delay = pd.to_timedelta(rng.uniform(1, 30, n) * DAY, unit="s")
    label_time = pd.Series(t + delay).where(y == 1)
    return pd.DataFrame(
        {"event_time": t, "is_fraud": y, "score": score, "amount": rng.uniform(5, 500, n), "label_time": label_time}
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return scored_frame()


@pytest.fixture(scope="module")
def result(frame):
    return run_audit(prepare(frame, Columns()), AuditOptions(n_boot=50))


# --- input validation (failure cases) -----------------------------------------------------------------
def test_prepare_names_missing_columns(frame):
    with pytest.raises(AuditInputError, match=r"missing column.*score"):
        prepare(frame.drop(columns="score"), Columns())


def test_prepare_rejects_bad_labels_and_degenerate_data(frame):
    with pytest.raises(AuditInputError, match="only 0 and 1"):
        prepare(frame.assign(is_fraud=frame.is_fraud * 2), Columns())
    with pytest.raises(AuditInputError, match="no fraud"):
        prepare(frame.assign(is_fraud=0), Columns())
    with pytest.raises(AuditInputError, match="every row"):
        prepare(frame.assign(is_fraud=1), Columns())
    with pytest.raises(AuditInputError, match="constant"):
        prepare(frame.assign(score=0.5), Columns())
    with pytest.raises(AuditInputError, match="at least"):
        prepare(frame.head(10), Columns())
    with pytest.raises(AuditInputError, match="no rows"):
        prepare(frame.head(0), Columns())
    with pytest.raises(AuditInputError, match="non-numeric"):
        prepare(frame.assign(is_fraud=frame.is_fraud.astype(object).where(frame.index > 0, "x")), Columns())
    with pytest.raises(AuditInputError, match="neither numeric"):
        prepare(frame.assign(event_time="not a time"), Columns())
    with pytest.raises(AuditInputError, match="amount column 'amt' not found"):
        prepare(frame, Columns(amount="amt"))


def test_prepare_drops_and_reports_unusable_rows(frame):
    bad = frame.copy()
    bad.loc[:4, "score"] = np.nan
    tab = prepare(bad, Columns())
    assert tab.dropped_rows == 5 and len(tab.y) == len(frame) - 5
    assert "5 rows dropped" in tab.notes[0]
    assert (np.diff(tab.t) >= 0).all()


def test_read_table_errors(tmp_path):
    with pytest.raises(AuditInputError, match="not found"):
        read_table(tmp_path / "nope.csv")
    (tmp_path / "x.txt").write_text("a")
    with pytest.raises(AuditInputError, match="unsupported"):
        read_table(tmp_path / "x.txt")
    (tmp_path / "bad.parquet").write_text("not parquet")
    with pytest.raises(AuditInputError, match="could not read"):
        read_table(tmp_path / "bad.parquet")


def test_numeric_seconds_and_unsorted_input_work(frame):
    f = frame.copy()
    f["event_time"] = f["event_time"].astype("int64") / 1e9
    f["label_time"] = f["label_time"].astype("int64").where(f["label_time"].notna()) / 1e9
    tab = prepare(f.sample(frac=1.0, random_state=1), Columns())
    assert (np.diff(tab.t) >= 0).all() and tab.label_t is not None


# --- analysis ------------------------------------------------------------------------------------------
def test_result_has_every_section(result):
    for k in ("summary", "headline", "split_gap", "windows", "daily_queue", "maturity", "dollars", "threshold", "calibration"):
        assert result[k], k
    h = result["headline"]
    for k in ("daily_queue_recall", "recall_at_budget", "pr_auc", "auc", "dollar_recall"):
        assert h[k]["lo"] <= h[k]["estimate"] <= h[k]["hi"] or k == "daily_queue_recall"
    assert result["summary"]["rows"] == 4_000
    json.dumps(result)  # JSON-safe: no NaN leaks


def test_audit_is_deterministic(frame):
    a = run_audit(prepare(frame, Columns()), AuditOptions(n_boot=30, seed=2))
    b = run_audit(prepare(frame, Columns()), AuditOptions(n_boot=30, seed=2))
    assert a == b


def test_optional_columns_omit_sections_with_a_note(frame):
    r = run_audit(prepare(frame.drop(columns=["amount", "label_time"]), Columns()), AuditOptions(n_boot=20))
    assert r["maturity"] is None and r["dollars"] is None and r["threshold"] is None
    assert any("label-maturity" in n for n in r["notes"]) and any("amount" in n for n in r["notes"])
    assert "dollar_recall" not in r["headline"]


def test_non_probability_score_skips_calibration(frame):
    r = run_audit(prepare(frame.assign(score=frame.score * 100 + 5), Columns()), AuditOptions(n_boot=20))
    assert r["calibration"] is None and any("calibration" in n for n in r["notes"])


def test_decaying_score_shows_a_positive_gap():
    f = scored_frame(n=20_000, seed=4, days=60)
    # a score that is informative early and pure noise in the last third of the file
    late = f["event_time"] > f["event_time"].min() + pd.Timedelta(days=40)
    f.loc[late, "score"] = 0.02 + 0.1 * np.random.default_rng(9).random(int(late.sum()))
    r = run_audit(prepare(f, Columns()), AuditOptions(n_boot=20, budget=0.03))
    g = r["split_gap"]
    assert g["gap"] > 0.2 and g["latest"]["estimate"] < g["random"]["estimate"]


def test_small_fraud_count_is_flagged():
    f = scored_frame(n=600, seed=5)
    f["is_fraud"] = 0
    f.loc[:5, "is_fraud"] = 1
    r = run_audit(prepare(f, Columns()), AuditOptions(n_boot=20))
    assert any("Only 6 fraud rows" in n for n in r["notes"])


# --- report ---------------------------------------------------------------------------------------------
def test_report_html_has_all_sections_and_is_self_contained(result):
    html = render_report(result, source="x.parquet")
    for sid in ("split", "queue", "maturity", "dollars", "threshold", "calibration", "limits"):
        assert f'id="{sid}"' in html, sid
    assert html.count("<svg") >= 4
    assert not re.search(r'(src|href)="https?://(?!riskernel\.com/\?r=gh-fraudkernel)', html)  # no remote assets
    assert "<script" not in html
    assert "riskernel.com/?r=gh-fraudkernel" in html


def test_report_escapes_source_name(result):
    assert "<img onerror" not in render_report(result, source="<img onerror=x>")


def test_report_text_follows_brand_rules(result):
    html = render_report(result).lower()
    assert PAT not in html and "riskernel\u2122" not in html


# --- CLI ------------------------------------------------------------------------------------------------
def test_help_lists_the_commands(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    for c in ("simulate", "audit"):
        assert c in out
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and __version__ in capsys.readouterr().out


def test_audit_command_csv_and_parquet(tmp_path, frame, capsys):
    frame.to_csv(tmp_path / "s.csv", index=False)
    frame.to_parquet(tmp_path / "s.parquet", index=False)
    for name in ("s.csv", "s.parquet"):
        out = tmp_path / f"{name}.html"
        assert main(["audit", str(tmp_path / name), "-o", str(out), "--boot", "20", "--json", str(tmp_path / "r.json")]) == 0
        assert out.read_text().startswith("<!doctype html>")
    assert json.loads((tmp_path / "r.json").read_text())["summary"]["rows"] == 4_000
    capsys.readouterr()


def test_audit_command_custom_columns_and_costs(tmp_path, frame):
    f = frame.rename(columns={"score": "risk", "is_fraud": "bad", "event_time": "ts", "amount": "amt", "label_time": "lt"})
    f.to_parquet(tmp_path / "c.parquet", index=False)
    cols = ["--score", "risk", "--label", "bad", "--time", "ts", "--amount", "amt", "--label-time", "lt"]
    costs = ["--queue-per-day", "5", "--review-cost", "1", "--friction-cost", "0"]
    args = ["audit", str(tmp_path / "c.parquet"), "-o", str(tmp_path / "o.html"), "--boot", "20", *cols, *costs]
    assert main(args) == 0
    assert "5 events a day" in (tmp_path / "o.html").read_text().replace("\n", " ")


def test_audit_command_failures_exit_2_with_a_message(tmp_path, frame, capsys):
    assert main(["audit", str(tmp_path / "missing.csv")]) == 2
    assert "not found" in capsys.readouterr().err
    frame.drop(columns="score").to_csv(tmp_path / "n.csv", index=False)
    assert main(["audit", str(tmp_path / "n.csv"), "-o", str(tmp_path / "o.html")]) == 2
    assert "--score" in capsys.readouterr().err
    assert not (tmp_path / "o.html").exists()
    frame.to_csv(tmp_path / "ok.csv", index=False)
    assert main(["audit", str(tmp_path / "ok.csv"), "--budget", "2"]) == 2
    assert main(["audit", str(tmp_path / "ok.csv"), "--boot", "0"]) == 2


def test_audit_file_api_writes_report(tmp_path, frame):
    frame.to_parquet(tmp_path / "a.parquet", index=False)
    res = audit_file(tmp_path / "a.parquet", tmp_path / "deep" / "r.html", options=AuditOptions(n_boot=10))
    assert (tmp_path / "deep" / "r.html").exists() and res["summary"]["fraud"] > 0


def test_simulate_command(tmp_path, capsys):
    assert main(["simulate", "--list"]) == 0
    assert "cnp_card_testing" in capsys.readouterr().out
    assert (
        main(["simulate", "cnp_card_testing", "-n", "1000", "--seed", "3", "-o", str(tmp_path), "--format", "parquet", "csv"])
        == 0
    )
    assert (tmp_path / "cnp_card_testing_seed3.parquet").exists() and (tmp_path / "cnp_card_testing_seed3.csv").exists()
    assert main(["simulate"]) == 2
    assert main(["simulate", "nope"]) == 2
    assert main(["simulate", "cnp_card_testing", "-n", "0"]) == 2
    capsys.readouterr()


def test_simulated_file_round_trips_through_audit(tmp_path):
    """Real chain: simulate writes a file, audit reads it (the file has no score column, so the message must say so)."""
    main(["simulate", "cnp_card_testing", "-n", "2000", "-o", str(tmp_path)])
    assert main(["audit", str(tmp_path / "cnp_card_testing_seed0.parquet")]) == 2


# --- audit --demo -----------------------------------------------------------------------------------------
MATURITY_HEADING = "3. Label maturity"


def test_demo_writes_a_report_with_the_label_maturity_section(tmp_path, capsys):
    out = tmp_path / "demo.html"
    assert main(["audit", "--demo", "-o", str(out), "--boot", "20", "--json", str(tmp_path / "d.json")]) == 0
    html = out.read_text()
    assert html.startswith("<!doctype html>") and MATURITY_HEADING in html
    assert "demo: simulated cnp_card_testing, seed 0" in html
    prov = json.loads((tmp_path / "d.json").read_text())["provenance"]
    assert prov["input_file"] == "demo: simulated cnp_card_testing, seed 0" and len(prov["input_sha256"]) == 64
    capsys.readouterr()


def test_demo_uses_200_resamples_unless_boot_is_given(tmp_path, monkeypatch):
    monkeypatch.setattr("fraudkernel._cli_audit_demo.demo_scores", lambda seed=0, **_: scored_frame(seed=seed))
    assert main(["audit", "--demo", "-o", str(tmp_path / "a.html"), "--json", str(tmp_path / "a.json")]) == 0
    assert json.loads((tmp_path / "a.json").read_text())["provenance"]["options"]["n_boot"] == 200
    assert main(["audit", "--demo", "-o", str(tmp_path / "b.html"), "--json", str(tmp_path / "b.json"), "--boot", "30"]) == 0
    assert json.loads((tmp_path / "b.json").read_text())["provenance"]["options"]["n_boot"] == 30


def test_demo_and_file_together_exit_2(tmp_path, frame, capsys):
    frame.to_csv(tmp_path / "ok.csv", index=False)
    assert main(["audit", str(tmp_path / "ok.csv"), "--demo", "-o", str(tmp_path / "o.html")]) == 2
    assert "exactly one" in capsys.readouterr().err and not (tmp_path / "o.html").exists()


def test_audit_with_neither_file_nor_demo_exits_2(tmp_path, capsys):
    assert main(["audit", "-o", str(tmp_path / "o.html")]) == 2
    assert "exactly one" in capsys.readouterr().err and not (tmp_path / "o.html").exists()


def test_demo_falls_back_to_scikit_learn_without_lightgbm(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "lightgbm", None)  # `import lightgbm` now raises ImportError
    from fraudkernel._cli_audit_demo import demo_scores

    table = demo_scores(seed=0, n_events=6_000)
    assert {"event_time", "amount", "is_fraud", "observed_label", "label_time", "score"} <= set(table.columns)
    assert table["score"].nunique() > 10
    out = tmp_path / "demo.html"
    assert main(["audit", "--demo", "-o", str(out), "--boot", "20"]) == 0
    assert MATURITY_HEADING in out.read_text()
