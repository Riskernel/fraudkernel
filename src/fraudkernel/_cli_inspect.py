"""CLI commands that describe the package's contracts: ``fraudkernel schema`` and ``fraudkernel detectors list``.

It also hangs the ``bench`` and ``data`` commands on the parser, so ``cli.py`` needs no new lines for them."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

__all__ = ["register_inspect_commands"]


def register_inspect_commands(sub: Any) -> None:
    """Add the ``schema`` and ``detectors`` subcommands to the CLI's subparser group."""
    s = sub.add_parser("schema", help="show the typed contracts (events, scores, configs, results)")
    s.add_argument("name", nargs="?", help="one contract by name; omit to list them all")
    s.add_argument("--json", action="store_true", help="print JSON Schema instead of a readable summary")
    s.set_defaults(handler=_schema)
    d = sub.add_parser("detectors", help="list the registered detectors")
    d.add_argument("action", choices=["list"], help="what to do")
    d.add_argument("--json", action="store_true", help="print the catalogue as JSON")
    d.set_defaults(handler=_detectors)
    from ._cli_bench import register_bench_commands
    from ._cli_papers import register_papers_commands
    from ._cli_serve import register_serve_commands
    from ._cli_stress import register_stress_commands
    from .data._cli import add_cli
    from .mcp.cli import register_mcp_commands

    register_bench_commands(sub)
    register_mcp_commands(sub)
    register_papers_commands(sub)
    register_serve_commands(sub)
    register_stress_commands(sub)
    add_cli(sub).set_defaults(handler=lambda a: a.func(a))  # the data commands carry their own runner in args.func


def _schema(args: argparse.Namespace) -> int:
    from .schema import json_schemas

    schemas = json_schemas()
    if args.name is not None and args.name not in schemas:
        print(f"fraudkernel schema: unknown contract {args.name!r}; choose from {sorted(schemas)}", file=sys.stderr)
        return 2
    chosen = schemas if args.name is None else {args.name: schemas[args.name]}
    if args.json:
        print(json.dumps(chosen if args.name is None else chosen[args.name], indent=2, sort_keys=True))
        return 0
    for name, sch in chosen.items():
        print(f"{name}: {(sch.get('description') or '').strip().splitlines()[0] if sch.get('description') else ''}")
        if args.name is not None:
            required = set(sch.get("required", []))
            for field, spec in sch.get("properties", {}).items():
                kind = spec.get("type") or ("one of " + "/".join(map(str, spec.get("enum", []))) if "enum" in spec else "any")
                print(f"  {field}: {kind}{'' if field in required else ' (optional)'}")
    return 0


def _detectors(args: argparse.Namespace) -> int:
    from .detectors import list_detectors

    rows = list_detectors()
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    for r in rows:
        print(f"{r['name']:<26} {r['paradigm']:<9} features={r['requires']['features']} labels={r['requires']['labels']}")
    return 0
