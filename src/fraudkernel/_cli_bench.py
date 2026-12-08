"""``fraudkernel bench run CONFIG``: run an experiment config and write its result file.

Exit codes: 0 ok, 2 usage error (config file missing), 3 config or schema validation error or unsupported detector
requirements (NotImplementedError), 4 the detector's requirements would leak the label (LeakageError), 1 any other error
raised while running (a detector's fit or score, say), reported as one line with no traceback. With ``--json`` stdout
carries one JSON document, also for errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["EXIT_HELP", "register_bench_commands"]

EXIT_HELP = (
    "exit codes: 0 ok, 1 runtime error, 2 usage error, 3 config or schema validation error or unsupported requirements, "
    "4 leakage (a detector asked for a truth or label-process column)"
)


def register_bench_commands(sub: Any) -> None:
    """Add the ``bench`` subcommand (``bench run``) to the CLI's subparser group."""
    b = sub.add_parser(
        "bench", help="run benchmark configs", description="Run experiment configs on the benchmark.", epilog=EXIT_HELP
    )
    bsub = b.add_subparsers(dest="bench_command", metavar="{run}", required=True)
    r = bsub.add_parser(
        "run",
        help="run an experiment config and write a result file",
        description="Run an experiment config (YAML).",
        epilog=EXIT_HELP,
    )
    r.add_argument("config", help="path to the experiment YAML (see experiments/)")
    r.add_argument("--scenarios", nargs="+", default=None, help="override the config's scenarios")
    r.add_argument("--seeds", nargs="+", type=int, default=None, help="override the config's seeds")
    r.add_argument(
        "--n-events", type=int, default=None, help="override the config's events per world (not comparable with the spec)"
    )
    r.add_argument("--workers", type=int, default=1, help="worker processes, one task per scenario and seed (default 1)")
    r.add_argument("--out", default=None, help="result file (default leaderboard/results/<config name>.json)")
    r.add_argument("--json", action="store_true", help="print one machine-readable JSON document on stdout")
    r.set_defaults(handler=_bench_run)


def _fail(args: argparse.Namespace, kind: str, message: str, code: int) -> int:
    if args.json:
        print(json.dumps({"error": kind, "message": message, "exit_code": code}, indent=2))
    else:
        print(f"fraudkernel bench run: {message}", file=sys.stderr)
    return code


def _one_line(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _bench_run(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from .bench.runner import run_config
    from .detectors import LeakageError
    from .schema import ExperimentConfig, SchemaError

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        return _fail(args, "usage", f"config file not found: {cfg_path}", 2)
    if args.workers < 1:
        return _fail(args, "usage", "--workers must be at least 1", 2)
    try:
        cfg = ExperimentConfig.from_yaml(cfg_path)
        rec = run_config(cfg, scenarios=args.scenarios, seeds=args.seeds, n_events=args.n_events, workers=args.workers)
    except LeakageError as exc:  # before ValueError: LeakageError and SchemaError are both ValueErrors
        return _fail(args, "LeakageError", str(exc), 4)
    except (SchemaError, ValidationError) as exc:  # config and schema validation only
        return _fail(args, type(exc).__name__, str(exc), 3)
    except NotImplementedError as exc:  # e.g. a detector asks for graph or sequence views this release does not build
        return _fail(args, "NotImplementedError", f"unsupported: {exc}", 3)
    except Exception as exc:  # a detector's fit or score, a worker crash: a runtime error, not a config error
        return _fail(args, type(exc).__name__, _one_line(exc), 1)
    out = Path(args.out) if args.out else Path("leaderboard") / "results" / f"{rec.config_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rec.to_json(), encoding="utf-8")
    if args.json:
        print(json.dumps({"out": str(out), "exit_code": 0, "result": json.loads(rec.to_json())}, indent=2, sort_keys=True))
        return 0
    print(f"{rec.benchmark} {rec.config_name}: detector {rec.detector.name}, {len(rec.rows)} task(s) -> {out}")
    for sc, ms in rec.summary.items():
        cells = ", ".join(f"{m} {v.mean:.3f}" for m, v in ms.items() if v.mean is not None)
        print(f"  {sc}: {cells}")
    if not rec.dataset.full_spec:
        print("  (not the frozen spec: scores are not comparable with the leaderboard)")
    return 0
