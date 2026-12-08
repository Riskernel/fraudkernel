"""Tests for audit v3 panels: JSONL guardkernel traces, PSI/KS drift, conformal triage, slicing, and paired diff."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from fraudkernel._palette import PALETTE
from fraudkernel.audit import AuditInputError, AuditOptions, Columns, prepare, read_table, render_report, run_audit, svg

DAY = 86_400.0


def _rich_frame(n: int = 2_400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.uniform(0.0, 40.0 * DAY, n)), unit="s")
    y = (rng.random(n) < 0.04).astype(int)
    rail = rng.choice(["card_cnp", "wire", "instant"], size=n)
    score = np.clip(0.02 + 0.25 * y + 0.40 * rng.random(n), 0.0, 1.0)
    challenger = np.clip(0.01 + 0.72 * y + 0.20 * rng.random(n), 0.0, 1.0)
    amount = rng.uniform(25.0, 600.0, n)
    delay = pd.to_timedelta(rng.uniform(1.0, 20.0, n) * DAY, unit="s")
    label_time = pd.Series(t + delay).where(y == 1)
    return pd.DataFrame(
        {
            "event_time": t,
            "is_fraud": y,
            "score": score,
            "challenger_score": challenger,
            "amount": amount,
            "label_time": label_time,
            "rail": rail,
        }
    )


def test_read_table_supports_nested_guardkernel_jsonl_and_flat_jsonl(tmp_path):
    rng = np.random.default_rng(0)
    nested = tmp_path / "audit_trace.jsonl"
    lines = []
    for i in range(120):
        fraud = int(i % 15 == 0)
        ts = (pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=i)).isoformat()
        rec = {
            "seq": i + 1,
            "timestamp": ts,
            "proposal": {
                "proposal_id": f"prop_{i}",
                "tool_name": "issue_refund" if i % 2 == 0 else "create_payout",
                "amount": f"{50 + i * 2:.2f}",
                "currency": "USD",
                "destination_corridor": "US",
                "account_id": f"acct_{i % 10}",
                "payee_id": f"payee_{i % 5}",
                "metadata": {"is_fraud": fraud, "scenario_id": f"S{(i % 20) + 1:02d}"},
            },
            "decision": {
                "action": "BLOCK" if fraud else "ALLOW",
                "risk_score": f"{0.85 if fraud else float(rng.uniform(0.02, 0.25)):.4f}",
            },
        }
        lines.append(json.dumps(rec))
    nested.write_text("\n".join(lines) + "\n", encoding="utf-8")

    df = read_table(nested)
    assert len(df) == 120
    assert {"event_time", "score", "amount", "is_fraud", "tool_name", "action"} <= set(df.columns)
    tab = prepare(df, Columns(label_time=None, slice_col="tool_name"))
    res = run_audit(tab, AuditOptions(n_boot=20))
    assert res["slices"]["column"] == "tool_name"
    assert res["drift"] is not None

    # Flat JSONL using ``label`` column (guardkernel export_audit_for_fraudkernel contract).
    flat = tmp_path / "exported.jsonl"
    flat_lines = [
        json.dumps(
            {
                "event_id": i,
                "event_time": (pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=i)).isoformat(),
                "amount": 100.0 + i,
                "score": 0.9 if i % 10 == 0 else 0.05 + 0.001 * i,
                "label": 1 if i % 10 == 0 else 0,
                "rail": "wire" if i % 2 == 0 else "card_cnp",
            }
        )
        for i in range(120)
    ]
    flat.write_text("\n".join(flat_lines) + "\n", encoding="utf-8")
    df_flat = read_table(flat)
    assert "is_fraud" in df_flat.columns
    tab_flat = prepare(df_flat, Columns(label_time=None, slice_col="rail"))
    assert len(tab_flat.y) == 120

    # Bad JSONL errors cleanly.
    bad = tmp_path / "bad.jsonl"
    bad.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(AuditInputError, match="could not read"):
        read_table(bad)


def test_audit_v3_sections_render_cleanly_with_palette_and_cursor_pointer():
    df = _rich_frame()
    cols = Columns(slice_col="rail", compare_score="challenger_score")
    tab = prepare(df, cols)
    res = run_audit(tab, AuditOptions(n_boot=30, seed=1))

    assert res["drift"] is not None and res["drift"]["status"] in {"stable", "moderate", "significant"}
    assert res["conformal_policy"] is not None and res["conformal_policy"]["optimized"] is not None
    assert res["slices"] is not None and res["slices"]["column"] == "rail"
    assert res["comparison"] is not None
    assert res["comparison"]["metrics"]["auc"]["challenger"] > res["comparison"]["metrics"]["auc"]["champion"]
    json.dumps(res)  # strictly JSON-safe

    html = render_report(res, source="rich.parquet")
    for sid in ("drift", "conformal", "slices", "comparison"):
        assert f'id="{sid}"' in html, sid
    assert "<details><summary>Recommended PolicyBundle YAML</summary>" in html
    assert "cursor:pointer" in html
    assert "<script" not in html
    assert not re.search(r'(src|href)="https?://(?!riskernel\.com/\?r=gh-fraudkernel)', html)

    # Every inline hex colour in rendered HTML must come from PALETTE.
    allowed = {v.lower() for v in PALETTE.values()}
    found_hex = {h.lower() for h in re.findall(r"(?<!&)#[0-9a-fA-F]{6}\b|(?<!&)#[0-9a-fA-F]{3}\b", html)}
    assert found_hex <= allowed, sorted(found_hex - allowed)


def test_audit_auto_amount_quartile_slices_and_missing_column_errors():
    df = _rich_frame(n=600)
    res = run_audit(prepare(df, Columns()), AuditOptions(n_boot=20))
    assert res["slices"] is not None and res["slices"]["column"] == "amount_quartile"
    assert len(res["slices"]["rows"]) == 4

    with pytest.raises(AuditInputError, match="slice column"):
        prepare(df, Columns(slice_col="no_such_col"))
    with pytest.raises(AuditInputError, match="comparison score column"):
        prepare(df, Columns(compare_score="no_such_score"))


def test_grouped_bar_chart_renders_and_handles_empty():
    markup = svg.grouped_bar_chart(
        ["B1", "B2", "B3"],
        [0.1, 0.2, 0.3],
        [0.15, 0.25, 0.2],
        name_a="Early",
        name_b="Latest",
        y_label="Share",
        title="Shift",
    )
    assert markup.startswith("<svg") and "Early" in markup and "Latest" in markup
    assert "Not enough data" in svg.grouped_bar_chart([], [], [], name_a="A", name_b="B", y_label="Y")


def test_audit_aliases_label_column_across_csv_parquet_jsonl_and_dataframe(tmp_path):
    """P0-CR2 regression: ``label`` aliases to ``is_fraud`` across CSV, Parquet, JSONL and DataFrames."""
    df_base = _rich_frame(n=240, seed=19).rename(columns={"is_fraud": "label"})
    assert "is_fraud" not in df_base.columns and "label" in df_base.columns

    # Direct DataFrame prepare() works with default Columns()
    tab_df = prepare(df_base, Columns())
    assert tab_df.y.any() and not tab_df.y.all()

    # CSV ingestion
    csv_path = tmp_path / "export.csv"
    df_base.to_csv(csv_path, index=False)
    df_csv = read_table(csv_path)
    assert "is_fraud" in df_csv.columns and "label" in df_csv.columns
    tab_csv = prepare(df_csv, Columns())
    assert len(tab_csv.y) == len(tab_df.y)

    # Parquet ingestion
    pq_path = tmp_path / "export.parquet"
    df_base.to_parquet(pq_path, index=False)
    df_pq = read_table(pq_path)
    assert "is_fraud" in df_pq.columns
    tab_pq = prepare(df_pq, Columns())
    assert len(tab_pq.y) == len(tab_df.y)

    # JSONL ingestion
    jl_path = tmp_path / "export.jsonl"
    df_json = df_base.copy()
    df_json["event_time"] = df_json["event_time"].astype(str)
    df_json["label_time"] = df_json["label_time"].astype(str).replace("NaT", "")
    jl_path.write_text("\n".join(json.dumps(r) for r in df_json.to_dict("records")) + "\n", encoding="utf-8")
    df_jl = read_table(jl_path)
    assert "is_fraud" in df_jl.columns
    tab_jl = prepare(df_jl, Columns(label_time=None))
    assert len(tab_jl.y) == len(tab_df.y)
