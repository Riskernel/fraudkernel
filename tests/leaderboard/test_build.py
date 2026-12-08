"""The leaderboard builder: deterministic, sorted by dollar recall with missing values last, verified flag from paper.yaml."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from fraudkernel.bench import leaderboard as lb
from fraudkernel.cli import main
from fraudkernel.schema.models import (
    CodeRecord,
    DatasetRecord,
    DetectorRecord,
    EnvironmentRecord,
    ResultRecord,
    SummaryValue,
    TimingRow,
)

REPO = Path(__file__).resolve().parents[2]


def _record(
    detector: str, dollar_recall: float | None, *, scenario: str = "alpha", benchmark: str = "fk-bench-v2", config: str = "cfg"
) -> ResultRecord:
    lo = None if dollar_recall is None else max(0.0, dollar_recall - 0.05)
    hi = None if dollar_recall is None else min(1.0, dollar_recall + 0.05)
    return ResultRecord(
        benchmark=benchmark,  # type: ignore[arg-type]
        config_name=config,
        config_sha256="0" * 64,
        detector=DetectorRecord(name=detector, params={}, version="1"),
        dataset=DatasetRecord(kind="sim", scenarios=[scenario], n_events=1000, seeds=[0, 1, 2], full_spec=True),
        rows=[],
        summary={scenario: {"dollar_recall": SummaryValue(mean=dollar_recall, lo=lo, hi=hi)}},
        code=CodeRecord(fraudkernel_version="0"),
        environment=EnvironmentRecord(python="3", platform="test", numpy="1", pandas="2", sklearn="1"),
        timing=[TimingRow(scenario=scenario, seed=0, score_median_us=5.0, score_p99_us=9.0, fit_seconds=1.0)],
    )


def _put(root: Path, rel: str, rec: ResultRecord) -> None:
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(rec.to_json(), encoding="utf-8")


def _order(text: str, names: list[str]) -> list[str]:
    rows = [
        ln for ln in text.splitlines() if ln.startswith("| ") and ln.split(" | ")[0] != "| #" and ln.split(" | ")[0][2:].isdigit()
    ]
    return [n for ln in rows for n in names if f" | {n} | " in ln]


def test_empty_state_is_deterministic(tmp_path):
    a = lb.build_markdown(tmp_path)
    assert a == lb.build_markdown(tmp_path)
    assert a.startswith("# Leaderboard") and "No result files yet" in a


def test_build_twice_is_byte_identical(tmp_path, capsys):
    _put(tmp_path, "leaderboard/results/a.json", _record("one", 0.4))
    _put(tmp_path, "leaderboard/results/b.json", _record("two", 0.6))
    assert main(["leaderboard", "build", "--root", str(tmp_path)]) == 0
    first = (tmp_path / "leaderboard" / "LEADERBOARD.md").read_bytes()
    assert main(["leaderboard", "build", "--root", str(tmp_path)]) == 0
    assert (tmp_path / "leaderboard" / "LEADERBOARD.md").read_bytes() == first
    assert main(["leaderboard", "build", "--check", "--root", str(tmp_path)]) == 0
    capsys.readouterr()


def test_sorted_by_dollar_recall_nulls_last(tmp_path):
    for name, v in [("low", 0.2), ("none", None), ("high", 0.5), ("mid", 0.3)]:
        _put(tmp_path, f"leaderboard/results/{name}.json", _record(name, v))
    text = lb.build_markdown(tmp_path)
    assert _order(text.split("### Timing")[0], ["low", "none", "high", "mid"]) == ["high", "mid", "low", "none"]
    assert "0.500 [0.450, 0.550]" in text
    assert " - |" in text  # the missing value shows as a dash
    assert "combined score" in text


def test_benchmarks_and_scenarios_are_never_mixed(tmp_path):
    _put(tmp_path, "leaderboard/results/a.json", _record("one", 0.4, benchmark="fk-bench-v1"))
    _put(tmp_path, "leaderboard/results/b.json", _record("two", 0.6, scenario="beta"))
    text = lb.build_markdown(tmp_path)
    assert text.index("## fk-bench-v1") < text.index("## fk-bench-v2")
    assert "### alpha" in text and "### beta" in text
    assert text.count("### Timing") == 2


def test_check_fails_when_the_file_is_edited_or_missing(tmp_path, capsys):
    _put(tmp_path, "leaderboard/results/a.json", _record("one", 0.4))
    assert main(["leaderboard", "build", "--check", "--root", str(tmp_path)]) == 1  # no file yet
    assert main(["leaderboard", "build", "--root", str(tmp_path)]) == 0
    board = tmp_path / "leaderboard" / "LEADERBOARD.md"
    board.write_text(board.read_text() + "edited by hand\n")
    capsys.readouterr()
    assert main(["leaderboard", "build", "--check", "--root", str(tmp_path), "--json"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["up_to_date"] is False and doc["exit_code"] == 1
    assert main(["leaderboard", "build", "--root", str(tmp_path)]) == 0
    assert main(["leaderboard", "build", "--check", "--root", str(tmp_path)]) == 0


def test_verified_flag_comes_from_paper_yaml(tmp_path):
    shutil.copytree(REPO / "research" / "papers" / "_template", tmp_path / "research" / "papers" / "_template")
    for pid, flag in [("yes_paper", "true"), ("no_paper", "false")]:
        assert main(["papers", "new", pid, "--paradigm", "tabular", "--root", str(tmp_path)]) == 0
        y = tmp_path / "research" / "papers" / pid / "paper.yaml"
        y.write_text(y.read_text().replace("verified: false", f"verified: {flag}"))
        _put(tmp_path, f"research/papers/{pid}/results/run.json", _record(pid, 0.3))
    _put(tmp_path, "leaderboard/results/ref.json", _record("ref_det", 0.2))
    verified = {e.record.detector.name: e.verified for e in lb.collect(tmp_path)}
    assert verified == {"ref_det": "reference", "yes_paper": "yes", "no_paper": "no"}
    text = lb.build_markdown(tmp_path)
    assert "| yes |" in text and "| no |" in text and "| reference |" in text


def test_unreadable_result_file_is_exit_3(tmp_path, capsys):
    f = tmp_path / "leaderboard" / "results" / "bad.json"
    f.parent.mkdir(parents=True)
    f.write_text("{not json")
    assert main(["leaderboard", "build", "--root", str(tmp_path)]) == 3
    capsys.readouterr()
    with pytest.raises(lb.LeaderboardError):
        lb.collect(tmp_path)


def test_committed_board_equals_the_build():
    assert lb.check_board(REPO), "leaderboard/LEADERBOARD.md is stale: run fraudkernel leaderboard build"
