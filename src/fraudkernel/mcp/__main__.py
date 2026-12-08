"""`python -m fraudkernel.mcp`: the same as `fraudkernel mcp serve`."""

from __future__ import annotations

import argparse
import sys

from .cli import EXIT_HELP, add_serve_arguments, run_serve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fraudkernel.mcp", description="Run the fraudkernel MCP server.", epilog=EXIT_HELP)
    add_serve_arguments(p)
    return run_serve(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
