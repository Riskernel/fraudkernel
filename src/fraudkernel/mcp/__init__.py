"""MCP server for fraudkernel: an AI assistant scores events, reviews alerts, runs benchmarks and reads the leaderboard.

MCP (the Model Context Protocol) is the standard way AI assistants call tools. This package needs the optional `mcp` extra
only to *build and run* the server (`pip install "fraudkernel[mcp]"`); importing the names below needs nothing extra.

The tools that touch live alerts talk to the scoring API through the small `ServeClient` interface, so the same server runs
against the HTTP API (`HttpServeClient`), against the in-process demo backend (`InMemoryServe`), or against any object that
has the same four methods. The tools that need no API (detectors, schemas, benchmark runs, the leaderboard) run in this process.
"""

from __future__ import annotations

from typing import Any

from .client import HttpServeClient, ServeClient, ServeError
from .local import LocalOps
from .memory import InMemoryServe

__all__ = ["HttpServeClient", "InMemoryServe", "LocalOps", "ServeClient", "ServeError", "TOOL_NAMES", "build_server"]

TOOL_NAMES: tuple[str, ...] = (
    "score_event",
    "score_agent_proposal",
    "list_alerts",
    "get_alert",
    "label_alert",
    "run_benchmark",
    "stress_test_detector",
    "get_leaderboard",
    "list_detectors",
    "describe_schema",
)


def build_server(client: ServeClient, ops: LocalOps | None = None, **kwargs: Any) -> Any:
    """Build the MCP server (needs the `mcp` extra). See :func:`fraudkernel.mcp.server.build_server`."""
    from .server import build_server as _build

    return _build(client, ops, **kwargs)
