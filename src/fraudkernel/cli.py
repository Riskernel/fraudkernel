"""Command line: ``fraudkernel simulate``, ``fraudkernel audit``, ``fraudkernel recipes``."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__

__all__ = ["RECIPES", "main"]

# The Algogen recipes that ship in this package: a generative model proposes, deterministic code decides.
RECIPES: tuple[tuple[str, str, str], ...] = (
    (
        "R1",
        "Rule proposer with an honest backtest gate",
        "A model proposes typed rules; code gates them on a time split with a precision floor.",
    ),
    (
        "R2",
        "Feature proposer with a point-in-time leakage guard",
        "A model proposes features; code keeps one only if its honest-split lift has a CI above zero.",
    ),
    (
        "R3",
        "News case to scenario config",
        "A model reads a case write-up into a simulator config; code range-checks it and applies realism guards.",
    ),
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fraudkernel",
        description="fraudkernel: a realistic synthetic fraud world and an honest backtest.",
    )
    p.add_argument("--version", action="version", version=f"fraudkernel {__version__}")
    sub = p.add_subparsers(dest="command", metavar="{simulate,audit,recipes}")

    s = sub.add_parser(
        "simulate",
        help="generate a synthetic fraud dataset",
        description="Simulate events and write Parquet and/or CSV plus a JSON data card.",
    )
    s.add_argument("scenario", nargs="?", help="scenario name (see --list)")
    s.add_argument("--list", action="store_true", dest="list_scenarios", help="list scenarios and exit")
    s.add_argument("-n", "--events", type=int, default=100_000, help="number of events (default 100000)")
    s.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    s.add_argument("-o", "--out", default="fraudkernel_out", help="output directory (default fraudkernel_out)")
    s.add_argument(
        "--format", nargs="+", choices=["parquet", "csv"], default=["parquet"], help="output format(s) (default parquet)"
    )

    a = sub.add_parser(
        "audit",
        help="audit your own fraud scores",
        description="Grade a Parquet/CSV of scores, labels and times; write a local HTML report. Nothing is uploaded.",
    )
    a.add_argument("file", help="Parquet or CSV file")
    a.add_argument("-o", "--out", default="fraudkernel_audit.html", help="HTML report path (default fraudkernel_audit.html)")
    a.add_argument("--json", dest="json_out", help="also write the numbers as JSON to this path")
    a.add_argument("--score", default="score", help="score column, higher = riskier (default score)")
    a.add_argument("--label", default="is_fraud", help="0/1 label column (default is_fraud)")
    a.add_argument("--time", default="event_time", help="event time column, timestamps or seconds (default event_time)")
    a.add_argument("--label-time", default="label_time", help="when each label arrived; optional (default label_time)")
    a.add_argument("--amount", default="amount", help="transaction amount; optional (default amount)")
    a.add_argument("--queue-per-day", type=int, help="events analysts review per day (default: budget x mean daily volume)")
    a.add_argument("--budget", type=float, default=0.01, help="share of events reviewed, for non-daily views (default 0.01)")
    a.add_argument("--review-cost", type=float, default=5.0, help="USD per review (illustrative default 5)")
    a.add_argument("--friction-cost", type=float, default=3.0, help="USD per wrongly alerted event (illustrative default 3)")
    a.add_argument("--loss-rate", type=float, default=1.0, help="share of an alerted fraud's amount you stop (default 1)")
    a.add_argument(
        "--unlabelled", choices=["drop", "negative"], default="drop",
        help="rows with an empty label: drop them (default, the count is printed) or count them as legitimate",
    )  # fmt: skip
    a.add_argument(
        "--capacity", type=int, help="analyst capacity per day for the cost-optimal threshold (default: the daily queue)"
    )
    a.add_argument(
        "--boot", type=int, default=1000,
        help="bootstrap resamples (default 1000). Run time grows with rows x resamples: about 0.1 s per resample on 200,000 rows "
        "(measured on a busy 2-thread machine), so the default takes minutes on a large file; use --boot 200 for a quick look",
    )  # fmt: skip
    a.add_argument("--seed", type=int, default=0, help="random seed (default 0)")

    sub.add_parser("recipes", help="list the Algogen recipes", description="List the Algogen recipes shipped in this package.")
    return p


def _simulate(args: argparse.Namespace) -> int:
    from . import list_scenarios, make
    from .sim import export

    if args.list_scenarios:
        for name, desc in list_scenarios().items():
            print(f"{name}\t{desc}")
        return 0
    if not args.scenario:
        print("fraudkernel simulate: give a scenario name, or --list to see them", file=sys.stderr)
        return 2
    if args.scenario not in list_scenarios():
        print(
            f"fraudkernel simulate: unknown scenario '{args.scenario}'. Choose from: {', '.join(list_scenarios())}",
            file=sys.stderr,
        )
        return 2
    if args.events < 1000:
        print("fraudkernel simulate: --events must be at least 1000", file=sys.stderr)
        return 2
    df = make(args.scenario, seed=args.seed, n_events=args.events)
    for path in export(df, args.out, formats=tuple(args.format)):
        print(path)
    print(
        "note: the files hold ground-truth columns (is_fraud, case_id, typology, loss_usd, label timing). "
        "Never train on them; use fraudkernel.make(..., view='observable') to see what a model may see.",
        file=sys.stderr,
    )
    return 0


def _audit(args: argparse.Namespace) -> int:
    from .audit import AuditInputError, AuditOptions, Columns, make_provenance, prepare, read_table, run_audit, write_report
    from .sim import CostModel

    try:
        cost = CostModel(review_cost_usd=args.review_cost, friction_cost_usd=args.friction_cost)
        opts = AuditOptions(
            budget=args.budget,
            queue_per_day=args.queue_per_day,
            n_boot=args.boot,
            seed=args.seed,
            cost=cost,
            loss_rate=args.loss_rate,
            capacity_per_day=args.capacity,
        )
        if not 0 < args.budget <= 1 or args.boot < 1 or (args.queue_per_day is not None and args.queue_per_day < 1):
            raise AuditInputError("--budget must be in (0, 1]; --boot and --queue-per-day must be positive")
        cols = Columns(args.score, args.label, args.time, args.label_time, args.amount)
        raw = read_table(args.file)
        tab = prepare(raw, cols, unlabelled=args.unlabelled)
        if tab.unlabelled:
            print(
                f"fraudkernel audit: {tab.unlabelled:,} of {len(raw):,} rows have no label ({1 - tab.labelled_share:.1%}); "
                f"unlabelled={tab.unlabelled_mode}",
                file=sys.stderr,
            )
        result = run_audit(tab, opts, provenance=make_provenance(args.file, cols, opts, len(raw), args))
        if result["summary"].get("low_label_share"):
            print(
                "fraudkernel audit: most rows have no label, so the graded rows are a selected sample. The daily-queue recall and "
                "the cost-optimal threshold are marked not meaningful (no threshold is computed), and dollar recall, PR-AUC and ROC AUC are "
                "flagged as computed on the labelled rows only; rerun with --unlabelled negative.",
                file=sys.stderr,
            )
        out = write_report(result, args.out, source=Path(args.file).name)
    except AuditInputError as exc:
        print(f"fraudkernel audit: {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2))
    print(out)
    return 0


def _recipes(_: argparse.Namespace) -> int:
    installed = importlib.util.find_spec("fraudkernel.algogen") is not None
    print("Algogen recipes in this package: a generative model proposes, deterministic code decides.")
    for rid, name, blurb in RECIPES:
        print(f"  {rid}  {name}\n      {blurb}")
    print("\nRun any recipe's notebook with no API key: it replays recorded responses.")
    if not installed:
        print("The fraudkernel.algogen package is not installed in this build.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``fraudkernel`` command. Returns the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return {"simulate": _simulate, "audit": _audit, "recipes": _recipes}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
