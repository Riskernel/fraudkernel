"""CLI tests for `fraudkernel stress`, Audit v3 (`--slice`, `--compare-score`, JSONL), and `fraudkernel serve --policy`."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from fraudkernel.cli import _build_parser, main


def test_cli_stress_json_and_table_and_validation(capsys):
    rc = main(
        [
            "stress",
            "hand_rules",
            "--scenario",
            "cnp_card_testing",
            "--seed",
            "0",
            "--n-events",
            "2000",
            "--budget",
            "0.05",
            "--attacks",
            "smurfing_split",
            "entity_rotation",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["detector"] == "hand_rules"
    assert out["scenario"] == "cnp_card_testing"
    assert len(out["rows"]) == 2
    assert {r["attack"] for r in out["rows"]} == {"smurfing_split", "entity_rotation"}

    rc_tab = main(
        [
            "stress",
            "hand_rules",
            "--scenario",
            "cnp_card_testing",
            "--n-events",
            "2000",
            "--attacks",
            "smurfing_split",
        ]
    )
    assert rc_tab == 0
    table_out = capsys.readouterr().out
    assert "smurfing_split" in table_out and "worst recall drop" in table_out

    assert main(["stress", "hand_rules", "--n-events", "500"]) == 2
    assert main(["stress", "hand_rules", "--budget", "1.5"]) == 2
    assert main(["stress", "no_such_detector", "--n-events", "2000"]) == 2


def test_cli_audit_v3_jsonl_slice_and_compare_score(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 300
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    jsonl_path = tmp_path / "agent_trace.jsonl"
    lines: list[str] = []
    tools = ("issue_refund", "create_payout", "initiate_wire")
    for i in range(n):
        is_fraud = int(rng.random() < 0.12)
        base_score = float(np.clip(rng.normal(0.75 if is_fraud else 0.20, 0.15), 0.0, 1.0))
        challenger = float(np.clip(rng.normal(0.85 if is_fraud else 0.15, 0.12), 0.0, 1.0))
        ts = (t0 + timedelta(hours=i * 2)).isoformat()
        rec = {
            "timestamp": ts,
            "is_fraud": is_fraud,
            "challenger": challenger,
            "proposal": {
                "proposal_id": f"p_{i}",
                "timestamp": ts,
                "tool_name": tools[i % len(tools)],
                "amount": float(round(rng.uniform(25.0, 800.0), 2)),
                "currency": "USD",
                "account_id": f"acct_{i % 30}",
            },
            "decision": {
                "action": "ALLOW" if base_score < 0.6 else "BLOCK",
                "risk_score": round(base_score, 4),
            },
        }
        lines.append(json.dumps(rec))
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Flatten check: add challenger at top level via CSV or verify JSONL with --slice tool_name
    html_out = tmp_path / "audit_v3.html"
    json_out = tmp_path / "audit_v3.json"
    rc = main(
        [
            "audit",
            str(jsonl_path),
            "--slice",
            "tool_name",
            "--boot",
            "50",
            "-o",
            str(html_out),
            "--json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert html_out.is_file() and json_out.is_file()
    html = html_out.read_text(encoding="utf-8")
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["drift"] is not None
    assert data["conformal_policy"] is not None
    assert data["slices"] is not None and data["slices"]["column"] == "tool_name"
    assert "<script" not in html.lower()
    assert "cursor:pointer" in html.replace(" ", "")

    # Also test --compare-score via flat JSONL
    flat_jsonl = tmp_path / "flat.jsonl"
    flat_lines = []
    for i in range(n):
        is_fraud = int(rng.random() < 0.12)
        flat_lines.append(
            json.dumps(
                {
                    "event_time": (t0 + timedelta(hours=i * 2)).isoformat(),
                    "score": float(np.clip(rng.normal(0.70 if is_fraud else 0.25, 0.15), 0.0, 1.0)),
                    "challenger_score": float(np.clip(rng.normal(0.85 if is_fraud else 0.15, 0.12), 0.0, 1.0)),
                    "is_fraud": is_fraud,
                    "amount": float(round(rng.uniform(20.0, 600.0), 2)),
                    "rail": "card_cnp" if i % 2 == 0 else "instant",
                }
            )
        )
    flat_jsonl.write_text("\n".join(flat_lines) + "\n", encoding="utf-8")
    cmp_html = tmp_path / "cmp.html"
    cmp_json = tmp_path / "cmp.json"
    rc2 = main(
        [
            "audit",
            str(flat_jsonl),
            "--slice",
            "rail",
            "--compare-score",
            "challenger_score",
            "--boot",
            "50",
            "-o",
            str(cmp_html),
            "--json",
            str(cmp_json),
        ]
    )
    assert rc2 == 0
    cmp_data = json.loads(cmp_json.read_text(encoding="utf-8"))
    assert cmp_data["comparison"] is not None and cmp_data["comparison"]["challenger_column"] == "challenger_score"
    assert cmp_data["slices"] is not None and cmp_data["slices"]["column"] == "rail"


def test_cli_serve_accepts_policy_and_rejects_bad_policy(tmp_path: Path, monkeypatch):
    parser = _build_parser()
    ns = parser.parse_args(["serve", "--policy", "policy.yaml", "--use-labels"])
    assert ns.policy == "policy.yaml" and ns.use_labels is True

    monkeypatch.setenv("FRAUDKERNEL_API_KEY", "super-secret-test-key-123456")
    rc = main(["serve", "--policy", str(tmp_path / "missing_policy.yaml")])
    assert rc == 2
