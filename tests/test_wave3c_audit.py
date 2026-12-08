"""Audit: a mostly unlabelled file in drop mode, the net-benefit chart range, and the --boot hint."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fraudkernel.audit import AuditOptions, Columns, prepare, render_report, run_audit
from fraudkernel.audit.report import _near_best
from fraudkernel.cli import main


def _selected_frame(n: int = 6000, labelled: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Most rows have no label; the labelled ones are mostly legitimate rows an old score sent for review (a selection)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.03).astype(float)
    score = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    lab = np.where(rng.random(n) < labelled, y, np.nan)
    t = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.random(n)) * 30 * 86400, unit="s")
    return pd.DataFrame({"score": score, "is_fraud": lab, "event_time": t, "amount": rng.uniform(5, 500, n)})


def _full_frame(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    df = _selected_frame(n, 1.0, seed)
    return df


COLS = Columns(label_time=None)


def test_low_label_share_drop_mode_marks_queue_and_threshold_not_meaningful():
    r = run_audit(prepare(_selected_frame(), COLS, "drop"), AuditOptions(n_boot=20))
    assert r["summary"]["low_label_share"] is True
    assert r["summary"]["not_meaningful"] == ["queue", "threshold"]
    assert r["daily_queue"]["not_meaningful"] is True
    assert r["threshold"] is None  # no threshold is computed, so none can alert on half the book
    assert any("--unlabelled negative" in n for n in r["notes"])
    assert r["dollars"] is not None  # other sections are untouched
    json.dumps(r)  # still JSON-serialisable


def test_low_label_share_report_says_so_in_tile_and_sections_and_prints_no_threshold():
    r = run_audit(prepare(_selected_frame(), COLS, "drop"), AuditOptions(n_boot=20))
    html = render_report(r)
    assert html.count("--unlabelled negative") >= 4  # warning, tile, section 2, section 5 (and a note)
    assert 'class="v muted">n/m<' in html  # the queue tile
    sec2 = html[html.index('id="queue"') : html.index('id="queue"') + 700]
    assert "Not meaningful" in sec2 and "of fraud caught" not in sec2
    sec5 = html[html.index('id="threshold"') : html.index('id="threshold"') + 700]
    assert "Not meaningful" in sec5
    assert "Alert on score at or above" not in html


def test_negative_mode_and_fully_labelled_files_are_unchanged():
    df = _selected_frame()
    neg = run_audit(prepare(df, COLS, "negative"), AuditOptions(n_boot=20))
    assert neg["summary"]["not_meaningful"] == [] and neg["daily_queue"]["not_meaningful"] is False
    assert neg["threshold"] is not None and neg["threshold"]["alert_share"] < 0.2
    full = run_audit(prepare(_full_frame(), COLS, "drop"), AuditOptions(n_boot=20))
    assert full["summary"]["not_meaningful"] == [] and full["threshold"] is not None
    html = render_report(full)
    assert "Alert on score at or above" in html and 'class="v muted">n/m<' not in html


def test_default_stays_drop_and_cli_prints_the_hint(tmp_path, capsys):
    p = tmp_path / "s.parquet"
    _selected_frame().to_parquet(p, index=False)
    out = tmp_path / "r.html"
    js = tmp_path / "r.json"
    assert main(["audit", str(p), "-o", str(out), "--json", str(js), "--boot", "20"]) == 0
    err = capsys.readouterr().err
    assert "unlabelled=drop" in err  # the default is unchanged
    assert "not meaningful" in err and "--unlabelled negative" in err
    data = json.loads(js.read_text())
    assert data["summary"]["not_meaningful"] == ["queue", "threshold"] and data["threshold"] is None
    assert main(["audit", str(p), "-o", str(out), "--boot", "20", "--unlabelled", "negative"]) == 0
    assert "not meaningful" not in capsys.readouterr().err


def test_audit_help_hints_at_the_boot_cost(capsys):
    with pytest.raises(SystemExit):
        main(["audit", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "--boot BOOT" in text and "quick look" in text and "Run time grows" in text


def test_net_benefit_chart_stops_at_analyst_capacity():
    df = _full_frame(8000)
    r = run_audit(prepare(df, COLS, "drop"), AuditOptions(n_boot=20, capacity_per_day=3))
    t = r["threshold"]
    assert max(t["curve"]["alerts"]) > 2 * t["max_alerts"]  # the stored curve runs far past capacity
    xs, ys = _near_best(t)
    assert len(xs) == len(ys) >= 3 and max(xs) <= t["max_alerts"]
    assert t["alerts"] in xs  # the chosen alert count is on the chart
    html = render_report(r)
    assert "up to analyst capacity" in html
    # the last x tick label of the net-benefit chart is the capacity, not the stored curve's far end
    far = f"{max(t['curve']['alerts']):,}"
    chart = html[html.index('id="threshold"') :]
    assert f">{far}<" not in chart


# ---- calibration bins: equal-width is an option, equal-count stays the default ----------------------------------------
def _old_equal_count(y, p, n_bins):
    order = np.argsort(p, kind="stable")
    return [
        (int(i.size), float(p[i].mean()), float(np.asarray(y, dtype=bool)[i].mean()))
        for i in np.array_split(order, min(n_bins, len(y)))
    ]


def test_calibration_default_is_still_equal_count_and_unchanged():
    from fraudkernel.eval import metrics as M

    rng = np.random.default_rng(5)
    p = rng.beta(0.5, 12, 5000)
    y = (rng.random(5000) < p).astype(int)
    want = _old_equal_count(y, p, 10)
    for kw in ({}, {"binning": "count"}):
        t = M.calibration_table(y, p, 10, **kw)
        got = list(zip(t.n.tolist(), t.mean_score.tolist(), t.fraud_rate.tolist(), strict=True))
        assert got == want  # bitwise: no published number moves
    assert M.expected_calibration_error(y, p, 10) == M.expected_calibration_error(y, p, 10, binning="count")


def test_calibration_equal_width_bins_hand_example():
    from fraudkernel.eval import metrics as M

    p = np.array([0.02, 0.04, 0.06, 0.55, 0.57, 0.95, 1.0, 0.0])
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    t = M.calibration_table(y, p, 5, binning="width")  # bins of width 0.2
    assert t["bin"].tolist() == [0, 2, 4]  # empty bins (0.2-0.4 and 0.6-0.8) are left out
    assert t["n"].tolist() == [4, 2, 2]  # 1.0 falls in the last bin, not a sixth one
    assert t["fraud_rate"].tolist() == pytest.approx([0.25, 0.5, 1.0])
    assert t["mean_score"].tolist() == pytest.approx([0.03, 0.56, 0.975])
    ece = (4 * abs(0.03 - 0.25) + 2 * abs(0.56 - 0.5) + 2 * abs(0.975 - 1.0)) / 8
    assert M.expected_calibration_error(y, p, 5, binning="width") == pytest.approx(ece)


def test_calibration_equal_width_differs_from_equal_count_on_rare_fraud():
    from fraudkernel.eval import metrics as M

    rng = np.random.default_rng(1)
    p = rng.beta(0.4, 20, 4000)
    y = (rng.random(4000) < p).astype(int)
    assert M.calibration_table(y, p, 10)["n"].max() < 500
    w = M.calibration_table(y, p, 10, binning="width")
    assert w["n"].iloc[0] > 3000  # nearly everything sits in the first equal-width bin
    assert int(w["n"].sum()) == 4000


def test_calibration_rejects_an_unknown_binning():
    from fraudkernel.eval import metrics as M

    with pytest.raises(ValueError, match="binning"):
        M.calibration_table([0, 1], [0.2, 0.4], binning="quantile")


def test_mostly_unlabelled_file_flags_dollar_recall_pr_auc_and_auc_as_labelled_only():
    r = run_audit(prepare(_selected_frame(), COLS, "drop"), AuditOptions(n_boot=20))
    s = r["summary"]
    assert s["low_label_share"] is True and s["labelled_only"] == ["dollar_recall", "pr_auc", "auc"]  # the same condition as n/m
    assert any("labelled" in n and "Dollar recall, PR-AUC and ROC AUC" in n for n in r["notes"])
    html = render_report(r)
    flag = f"on the labelled {s['labelled_share']:.1%} only (selected sample)"
    assert html.count(flag) == 4  # the dollar-recall, PR-AUC and ROC AUC tiles, and the dollar section
    for tile in ("Dollar recall", "PR-AUC", "ROC AUC"):
        i = html.index(f'<div class="k">{tile}</div>')
        assert flag in html[i : i + 400], tile
    sec4 = html[html.index('id="dollars"') :].split("</section>")[0]
    assert flag in sec4
    json.dumps(r)


def test_mostly_labelled_file_has_no_labelled_only_flag():
    for df, mode in ((_full_frame(), "drop"), (_selected_frame(), "negative"), (_selected_frame(labelled=0.5), "drop")):
        r = run_audit(prepare(df, COLS, mode), AuditOptions(n_boot=20))
        assert "labelled_only" not in r["summary"] and not any("computed on the labelled" in n for n in r["notes"])
        assert "only (selected sample)" not in render_report(r)


def test_cli_stderr_names_the_labelled_only_rows(tmp_path, capsys):
    p = tmp_path / "s.parquet"
    _selected_frame().to_parquet(p, index=False)
    assert main(["audit", str(p), "-o", str(tmp_path / "r.html"), "--boot", "20"]) == 0
    err = " ".join(capsys.readouterr().err.split())
    assert "dollar recall, PR-AUC and ROC AUC are flagged as computed on the labelled rows only" in err
