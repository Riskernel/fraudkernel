"""CLI for the paper hub and the leaderboard: ``papers new|check|list`` and ``leaderboard build``.

Exit codes: 0 ok, 2 usage error (bad id, folder exists or is missing), 3 contract failure (``papers check``) or an
unreadable result file (``leaderboard build``), 1 for ``leaderboard build --check`` when the file on disk differs
from the build. ``--json`` prints one JSON document on stdout, errors included. ``--root`` names the repository root
(default: the nearest folder holding research/papers).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["EXIT_HELP", "register_papers_commands"]

EXIT_HELP = "exit codes: 0 ok, 2 usage error, 3 contract failure or unreadable result file, 1 board differs (build --check)"


def register_papers_commands(sub: Any) -> None:
    """Add the ``papers`` and ``leaderboard`` subcommands to the CLI's subparser group."""
    from .bench.papers import PAPER_PARADIGMS

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", default=None, help="repository root (default: nearest folder holding research/papers)")
        p.add_argument("--json", action="store_true", help="print one machine-readable JSON document on stdout")

    p = sub.add_parser(
        "papers", help="the paper hub: new, check, list", description="Create, check and list paper folders.", epilog=EXIT_HELP
    )
    psub = p.add_subparsers(dest="papers_command", metavar="{new,check,list}", required=True)
    n = psub.add_parser("new", help="copy the template into research/papers/<id>", epilog=EXIT_HELP)
    n.add_argument("id", help="lower-case identifier: the folder name and the registered detector name")
    n.add_argument("--paradigm", required=True, choices=PAPER_PARADIGMS, help="the paper's paradigm")
    common(n)
    n.set_defaults(handler=_papers_new)
    c = psub.add_parser("check", help="run the contract on a paper folder", epilog=EXIT_HELP)
    c.add_argument("id", help="paper id, or the path of a paper folder")
    c.add_argument("--time-limit", type=float, default=60.0, help="seconds the whole check may take (default 60)")
    common(c)
    c.set_defaults(handler=_papers_check)
    li = psub.add_parser("list", help="list the paper folders", epilog=EXIT_HELP)
    common(li)
    li.set_defaults(handler=_papers_list)

    lb = sub.add_parser(
        "leaderboard",
        help="rebuild the leaderboard from the result files",
        description="Build leaderboard/LEADERBOARD.md from the result files.",
        epilog=EXIT_HELP,
    )
    lsub = lb.add_subparsers(dest="leaderboard_command", metavar="{build}", required=True)
    b = lsub.add_parser("build", help="write leaderboard/LEADERBOARD.md", epilog=EXIT_HELP)
    b.add_argument("--check", action="store_true", help="write nothing; exit 1 when the file on disk differs from the build")
    b.add_argument("--out", default=None, help="board file (default <root>/leaderboard/LEADERBOARD.md)")
    common(b)
    b.set_defaults(handler=_leaderboard_build)


def _root(args: argparse.Namespace) -> Path:
    from .bench.papers import find_root

    return Path(args.root) if args.root else find_root()


def _fail(args: argparse.Namespace, command: str, kind: str, message: str, code: int) -> int:
    if args.json:
        print(json.dumps({"error": kind, "message": message, "exit_code": code}, indent=2))
    else:
        print(f"fraudkernel {command}: {message}", file=sys.stderr)
    return code


def _papers_new(args: argparse.Namespace) -> int:
    from .bench.papers import PaperError, new_paper

    try:
        target = new_paper(_root(args), args.id, args.paradigm)
    except PaperError as exc:
        return _fail(args, "papers new", "usage", str(exc), 2)
    if args.json:
        print(json.dumps({"created": str(target), "id": args.id, "paradigm": args.paradigm, "exit_code": 0}, indent=2))
    else:
        print(f"created {target}")
        print(f"next: fill paper.yaml and CITATION.bib, write detector.py, then run: fraudkernel papers check {args.id}")
    return 0


def _resolve_folder(args: argparse.Namespace) -> Path | None:
    from .bench.papers import papers_dir

    as_path = Path(args.id)
    if (as_path / "paper.yaml").is_file() or (as_path / "detector.py").is_file():
        return as_path
    folder = papers_dir(_root(args)) / args.id
    return folder if folder.is_dir() else None


def _papers_check(args: argparse.Namespace) -> int:
    from .bench.papers_check import check_paper

    folder = _resolve_folder(args)
    if folder is None:
        return _fail(args, "papers check", "usage", f"no paper folder {args.id!r} (see: fraudkernel papers list)", 2)
    rep = check_paper(folder.resolve(), time_limit=args.time_limit)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, sort_keys=True))
        return 0 if rep.ok else 3
    for s in rep.steps:
        print(f"  {s.status.upper():<5} {s.name:<12} {s.detail}")
    for w in rep.warnings:
        print(f"  WARN  {w}")
    print(f"{rep.paper_id}: {'OK' if rep.ok else 'CONTRACT FAILURE'} in {rep.seconds:.1f} s")
    return 0 if rep.ok else 3


def _papers_list(args: argparse.Namespace) -> int:
    from .bench.papers import list_papers

    rows = list_papers(_root(args))
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    if not rows:
        print("no paper folders yet (create one with: fraudkernel papers new <id> --paradigm tabular)")
    for r in rows:
        print(
            f"{r['id']:<16} {str(r['paradigm']):<9} {str(r['year']):<5} "
            f"verified={r['verified']} results={r['results']}  {r['status']}"
        )
    return 0


def _leaderboard_build(args: argparse.Namespace) -> int:
    from .bench import leaderboard as lb

    root = _root(args)
    out = Path(args.out) if args.out else None
    try:
        if args.check:
            same = lb.check_board(root, out)
            path = out or lb.board_path(root)
            if args.json:
                print(json.dumps({"path": str(path), "up_to_date": same, "exit_code": 0 if same else 1}, indent=2))
            elif same:
                print(f"{path} is up to date")
            else:
                print(f"{path} differs from the build; run: fraudkernel leaderboard build", file=sys.stderr)
            return 0 if same else 1
        path = lb.write_board(root, out)
        summary = lb.board_summary(root)
    except lb.LeaderboardError as exc:
        return _fail(args, "leaderboard build", "LeaderboardError", str(exc), 3)
    if args.json:
        print(json.dumps({"path": str(path), "exit_code": 0, **summary}, indent=2))
    else:
        print(f"wrote {path} ({summary['result_files']} result file(s))")
    return 0
