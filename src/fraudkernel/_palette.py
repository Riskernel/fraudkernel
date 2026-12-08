"""The one colour palette, importable without matplotlib (the audit report and fraudkernel.viz share it)."""

from __future__ import annotations

PALETTE: dict[str, str] = {
    "surface": "#fcfcfb",
    "ink": "#1f2933",  # text, primary
    "muted": "#6b7280",  # secondary text, context marks
    "grid": "#e5e7eb",
    "blue": "#2c7fb8",
    "red": "#c0392b",  # loss, alert, the thing to look at
    "teal": "#2a9d8f",
    "amber": "#a87400",
}

FONT_BODY = "'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"
