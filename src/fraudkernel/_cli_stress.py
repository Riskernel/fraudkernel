"""CLI command ``fraudkernel stress``: synthetic adversarial evasion stress-testing for detectors."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

__all__ = ["register_stress_commands"]


def register_stress_commands(sub: Any) -> None:
    """Add ``fraudkernel stress`` to the CLI's subparser group."""
    p = sub.add_parser(
        "stress",
        help="stress-test a detector against synthetic evasion transforms",
        description=(
            "Measure how a detector's recall degrades under synthetic evasion transforms "
            "(smurfing_split, entity_rotation, amount_mimicry, velocity_pacing, label_delay_shock)."
        ),
    )
    p.add_argument("detector", help="registered detector name (see: fraudkernel detectors list)")
    p.add_argument("--scenario", default="cnp_card_testing", help="synthetic scenario name (default %(default)s)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default %(default)s)")
    p.add_argument("--n-events", type=int, default=20_000, help="synthetic event count, at least 1000 (default %(default)s)")
    p.add_argument("--budget", type=float, default=0.01, help="alert budget in (0, 1] (default %(default)s)")
    p.add_argument(
        "--attacks",
        nargs="+",
        default=None,
        help="subset of evasion transforms to run (default: all five)",
    )
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(handler=_stress)


def _stress(args: argparse.Namespace) -> int:
    if args.n_events < 1000:
        print("fraudkernel stress: --n-events must be at least 1000", file=sys.stderr)
        return 2
    if not 0.0 < args.budget <= 1.0:
        print("fraudkernel stress: --budget must be in (0, 1]", file=sys.stderr)
        return 2
    from .bench.stress import evasion_stress_test

    try:
        report = evasion_stress_test(
            args.detector,
            args.scenario,
            seed=args.seed,
            attacks=args.attacks,
            budget=args.budget,
            n_events=args.n_events,
        )
    except (KeyError, ValueError) as exc:
        print(f"fraudkernel stress: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"fraudkernel stress: {exc}", file=sys.stderr)
        return 3

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0

    print(
        f"stress test: detector={report.detector} scenario={report.scenario} "
        f"seed={report.seed} n_events={report.n_events} budget={report.budget:.3g}"
    )
    print(f"{'attack':<20} {'clean':>8} {'evaded':>8} {'drop':>8} {'retain':>8} {'$drop':>8} {'pr_auc':>8}")
    for row in report.rows:
        print(
            f"{row.attack:<20} {row.clean_recall:>8.4f} {row.evaded_recall:>8.4f} "
            f"{row.recall_drop:>+8.4f} {row.recall_retention:>8.4f} "
            f"{row.dollar_recall_drop:>+8.4f} {row.evaded_pr_auc:>8.4f}"
        )
    print(f"worst recall drop: {report.worst_drop:+.4f}")
    return 0
