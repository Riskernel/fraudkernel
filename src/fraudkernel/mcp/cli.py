"""`fraudkernel mcp serve`: start the MCP server over stdio (for a local assistant) or streamable HTTP.

Exit codes: 0 ok, 2 usage error (no backend chosen, bad URL, non-loopback host without a token), 3 the optional `mcp` extra
is missing.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

__all__ = ["add_serve_arguments", "register_mcp_commands", "run_serve", "serve_http"]

EXIT_HELP = "exit codes: 0 ok, 2 usage error, 3 the optional mcp extra is not installed"
ENV_URL = "FRAUDKERNEL_SERVE_URL"
ENV_TOKEN = "FRAUDKERNEL_MCP_TOKEN"
MIN_TOKEN_CHARS = 16


def add_serve_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--serve-url", default=None, help=f"base URL of the scoring API (default: ${ENV_URL})")
    p.add_argument("--demo", action="store_true", help="use the in-process demo backend instead of a scoring API")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio", help="default stdio")
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help=f"bind address for streamable-http (default 127.0.0.1; any other address needs ${ENV_TOKEN})",
    )
    p.add_argument("--port", type=int, default=8765, help="port for streamable-http (default 8765)")
    p.add_argument("--results-dir", default="leaderboard/results", help="where benchmark results are read and written")
    p.add_argument("--experiments-dir", default="experiments", help="where named experiment configs live")


def register_mcp_commands(sub: Any) -> None:
    """Add the `mcp` subcommand (`mcp serve`) to the CLI's subparser group."""
    m = sub.add_parser("mcp", help="MCP server for AI assistants", description="Run the MCP server.", epilog=EXIT_HELP)
    msub = m.add_subparsers(dest="mcp_command", metavar="{serve}", required=True)
    s = msub.add_parser("serve", help="start the MCP server", description="Start the MCP server.", epilog=EXIT_HELP)
    add_serve_arguments(s)
    s.set_defaults(handler=run_serve)


def serve_http(server: Any, host: str, port: int, token: str | None) -> None:
    """Run the streamable HTTP app under uvicorn, behind the bearer guard when a token is set."""
    import uvicorn

    from .httpauth import build_http_app

    uvicorn.run(build_http_app(server, host, token), host=host, port=port, log_level="info")


def run_serve(args: argparse.Namespace) -> int:
    url = args.serve_url or os.environ.get(ENV_URL)
    if args.demo and url:
        print("fraudkernel mcp serve: choose either --demo or --serve-url, not both", file=sys.stderr)
        return 2
    if not args.demo and not url:
        print(f"fraudkernel mcp serve: give --serve-url (or set {ENV_URL}) or use --demo", file=sys.stderr)
        return 2
    token = os.environ.get(ENV_TOKEN) or None
    if args.transport == "streamable-http":
        from .httpauth import is_loopback

        if not is_loopback(args.host) and token is None:
            print(
                f"fraudkernel mcp serve: host {args.host!r} is not loopback; "
                f"set {ENV_TOKEN} (at least {MIN_TOKEN_CHARS} characters) so clients must send it as a bearer token, "
                "or bind 127.0.0.1",
                file=sys.stderr,
            )
            return 2
        if token is not None and len(token) < MIN_TOKEN_CHARS:
            print(
                f"fraudkernel mcp serve: {ENV_TOKEN} is too short (need at least {MIN_TOKEN_CHARS} characters)", file=sys.stderr
            )
            return 2
    try:
        from .client import HttpServeClient
        from .local import LocalOps
        from .memory import InMemoryServe
        from .server import build_server
    except ImportError as exc:
        print(f"fraudkernel mcp serve: {exc}", file=sys.stderr)
        return 3
    try:
        client = InMemoryServe() if args.demo else HttpServeClient(str(url), api_key=os.environ.get("FRAUDKERNEL_API_KEY"))
    except ValueError as exc:
        print(f"fraudkernel mcp serve: {exc}", file=sys.stderr)
        return 2
    server = build_server(client, LocalOps(args.results_dir, args.experiments_dir))
    if args.transport == "stdio":
        server.run("stdio")
    else:
        serve_http(server, args.host, args.port, token)
    return 0
