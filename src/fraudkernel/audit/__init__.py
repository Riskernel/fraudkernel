"""``fraudkernel audit``: grade your own fraud scores and write a local HTML report."""

from __future__ import annotations

from pathlib import Path

from .analysis import AuditOptions, run_audit
from .data import AuditInputError, AuditTable, Columns, prepare, read_table
from .report import render_report, write_report

__all__ = [
    "AuditInputError", "AuditOptions", "AuditTable", "Columns", "audit_file", "prepare", "read_table",
    "render_report", "run_audit", "write_report",
]  # fmt: skip


def audit_file(path: str | Path, out: str | Path, columns: Columns | None = None, options: AuditOptions | None = None) -> dict:
    """Read ``path`` (Parquet or CSV), run the audit, write the HTML report to ``out``; return the result dict."""
    tab = prepare(read_table(path), columns or Columns())
    result = run_audit(tab, options)
    write_report(result, out, source=Path(path).name)
    return result
