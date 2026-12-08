"""The leaderboard: ``leaderboard/LEADERBOARD.md`` rebuilt byte for byte from the result files.

Inputs are the result records under ``leaderboard/results/*.json`` and ``research/papers/<id>/results/*.json``. Nothing else is
read: no clock, no git state, so the same files always give the same text.

Layout and rules:

- one section per benchmark version, one table per scenario inside it (rows from different versions or scenarios are never mixed);
- there is no single combined score, so the rows are sorted by dollar recall (the mean over seeds), highest first, a missing value
  last, ties by detector, config and file path;
- every number is the mean over seeds; dollar recall also shows its 95% percentile bootstrap interval; a missing value is ``-``;
- every row says its benchmark version, events per world, seeds, that the data is generated, whether it ran the frozen spec, and
  whether it is verified (a paper row takes the flag from its paper.yaml; a row under ``leaderboard/results`` is a
  maintainer's reference run and shows ``reference``);
- timing is in a separate table per benchmark version: it varies from machine to machine and is never ranked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..schema import ResultRecord
from .papers import PaperMeta, papers_dir

__all__ = ["LeaderboardError", "board_path", "build_markdown", "check_board", "collect", "write_board"]

HEADER = "# Leaderboard\n"
COLUMNS: tuple[tuple[str, str], ...] = (
    ("dollar_recall", "dollar recall (95% interval)"),
    ("recall_at_budget", "recall at budget"),
    ("pr_auc", "PR-AUC"),
    ("case_recall", "case recall"),
    ("recall_at_fpr_0.001", "recall at 0.1% FPR"),
    ("recall_at_fpr_0.01", "recall at 1% FPR"),
    ("drift_degradation", "drift degradation"),
    ("reason_code_coverage", "reason-code coverage"),
    ("reason_code_stability", "reason-code stability"),
)


class LeaderboardError(ValueError):
    """A result file could not be read or does not validate. The CLI maps it to exit code 3."""


@dataclass(frozen=True)
class Entry:
    """One result file with what the board needs to show about it."""

    path: str  # posix path relative to the root
    record: ResultRecord
    verified: str  # "yes" | "no" | "reference"


def board_path(root: Path) -> Path:
    """``<root>/leaderboard/LEADERBOARD.md``."""
    return Path(root) / "leaderboard" / "LEADERBOARD.md"


def collect(root: Path) -> list[Entry]:
    """Every result record under the root, validated, in path order."""
    root = Path(root)
    found: list[tuple[Path, str]] = []
    for f in sorted((root / "leaderboard" / "results").glob("*.json")):
        found.append((f, "reference"))
    base = papers_dir(root)
    for folder in sorted(base.iterdir()) if base.is_dir() else []:
        if not folder.is_dir() or folder.name.startswith(("_", ".")):
            continue
        results = sorted((folder / "results").glob("*.json"))
        if not results:
            continue
        try:
            verified = "yes" if PaperMeta.from_yaml(folder / "paper.yaml").verified else "no"
        except ValueError as exc:
            raise LeaderboardError(f"{folder / 'paper.yaml'}: {exc}") from exc
        found.extend((f, verified) for f in results)
    entries = []
    for f, verified in found:
        try:
            rec = ResultRecord.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise LeaderboardError(f"{f}: not a valid result record ({str(exc).splitlines()[0]})") from exc
        entries.append(Entry(f.relative_to(root).as_posix(), rec, verified))
    return entries


def _num(v: float | None, spec: str = ".3f") -> str:
    return "-" if v is None else format(v, spec)


def _seeds(seeds: list[int]) -> str:
    s = sorted(seeds)
    if len(s) > 1 and s == list(range(s[0], s[-1] + 1)):
        return f"{s[0]}-{s[-1]}"
    return ",".join(str(x) for x in s)


def _cell(entry: Entry, scenario: str, metric: str) -> str:
    v = entry.record.summary.get(scenario, {}).get(metric)
    if v is None or v.mean is None:
        return "-"
    if metric == "dollar_recall" and v.lo is not None and v.hi is not None:
        return f"{v.mean:.3f} [{v.lo:.3f}, {v.hi:.3f}]"
    return f"{v.mean:.3f}"


def _sort_key(entry: Entry, scenario: str) -> tuple[int, float, str, str, str]:
    v = entry.record.summary.get(scenario, {}).get("dollar_recall")
    mean = None if v is None else v.mean
    return (
        1 if mean is None else 0,
        0.0 if mean is None else -mean,
        entry.record.detector.name,
        entry.record.config_name,
        entry.path,
    )


def _table(rows: list[list[str]], head: list[str]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _timing(entry: Entry) -> list[str]:
    def mean(values: list[float | None]) -> float | None:
        v = [x for x in values if x is not None]
        return sum(v) / len(v) if v else None

    t = entry.record.timing
    return [
        _num(mean([r.score_median_us for r in t]), ".1f"),
        _num(mean([r.score_p99_us for r in t]), ".1f"),
        _num(mean([r.fit_seconds for r in t]), ".1f"),
    ]


def build_markdown(root: Path) -> str:
    """The full text of LEADERBOARD.md for the result files under ``root``."""
    entries = collect(root)
    lines = [
        HEADER,
        "Built by `fraudkernel leaderboard build` from the result files in `leaderboard/results/` and "
        "`research/papers/<id>/results/`. Do not edit by hand: `fraudkernel leaderboard build --check` fails when this file "
        "differs from what the result files give.",
        "",
        "Every row was measured on generated data (the fraudkernel simulator), with labels that arrive late. There is no single "
        "combined score: the rows are sorted by dollar recall, highest first, and each scenario has its own table. Every number "
        "is the mean over the seeds shown. A dash means the metric was not measured or is not defined for that run.",
        "",
        "- **spec**: `frozen` when the run used the benchmark's frozen scenarios, seeds and event count; `NOT the frozen spec` "
        "when it used fewer, so its numbers are not comparable with frozen rows.",
        "- **verified**: `yes` after a maintainer re-ran the paper's full config; `no` before; "
        "`reference` for a maintainer's own reference run under `leaderboard/results/`.",
        "",
    ]
    if not entries:
        lines += [
            "No result files yet. Run `fraudkernel bench run experiments/smoke.yaml` or a paper's config, "
            "then rebuild this file.",
            "",
        ]
        return "\n".join(lines)
    for bench in sorted({e.record.benchmark for e in entries}):
        group = [e for e in entries if e.record.benchmark == bench]
        lines += [f"## {bench}", ""]
        for sc in sorted({s for e in group for s in e.record.summary}):
            rows_for = sorted((e for e in group if sc in e.record.summary), key=lambda e: _sort_key(e, sc))
            lines += [f"### {sc}", ""]
            head = ["#", "detector", "config", "events", "seeds", "data", "spec", "verified", *(label for _, label in COLUMNS)]
            body = []
            for i, e in enumerate(rows_for, 1):
                d = e.record.dataset
                body.append(
                    [
                        str(i),
                        e.record.detector.name,
                        e.record.config_name,
                        f"{d.n_events:,}",
                        _seeds(d.seeds),
                        "generated",
                        "frozen" if d.full_spec else "NOT the frozen spec",
                        e.verified,
                        *(_cell(e, sc, m) for m, _ in COLUMNS),
                    ]
                )
            lines += [*_table(body, head), ""]
        lines += [
            f"### Timing, {bench}",
            "",
            "Mean over the scenarios and seeds of each run; not ranked and not comparable across machines.",
            "",
        ]
        trows = [
            [e.record.detector.name, e.record.config_name, e.path, *_timing(e)]
            for e in sorted(group, key=lambda e: (e.record.detector.name, e.record.config_name, e.path))
        ]
        lines += [*_table(trows, ["detector", "config", "result file", "score median (us)", "score p99 (us)", "fit (s)"]), ""]
    return "\n".join(lines)


def write_board(root: Path, out: Path | None = None) -> Path:
    """Write the board (default ``leaderboard/LEADERBOARD.md``) and return its path."""
    path = Path(out) if out else board_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_markdown(root), encoding="utf-8", newline="\n")
    return path


def check_board(root: Path, out: Path | None = None) -> bool:
    """True when the file on disk equals what the result files build (a missing file counts as different)."""
    path = Path(out) if out else board_path(root)
    return path.is_file() and path.read_bytes() == build_markdown(root).encode("utf-8")


def board_summary(root: Path) -> dict[str, int]:
    """Counts for the ``--json`` output of the build command."""
    entries = collect(root)
    return {"result_files": len(entries), "benchmarks": len({e.record.benchmark for e in entries})}


def dumps(obj: object) -> str:
    """Stable JSON used by the CLI."""
    return json.dumps(obj, indent=2, sort_keys=True)
