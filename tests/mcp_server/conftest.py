"""MCP server tests need the optional `mcp` extra; without it they are skipped."""

from __future__ import annotations

import pytest

pytest.importorskip("mcp.server", reason="needs the optional mcp extra")
