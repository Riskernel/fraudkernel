"""``fraudkernel audit``: grade your own fraud scores and write a local HTML report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .analysis import AuditOptions, run_audit
from .data import AuditInputError, AuditTable, Columns, prepare, read_table
from .report import render_report, write_report

__all__ = [
    "make_provenance", "AuditInputError", "AuditOptions", "AuditTable", "Columns", "audit_file", "prepare", "read_table",
    "render_report", "run_audit", "write_report",
]  # fmt: skip


def audit_file(path: str | Path, out: str | Path, columns: Columns | None = None, options: AuditOptions | None = None) -> dict:
    """Read ``path`` (Parquet or CSV), run the audit, write the HTML report to ``out``; return the result dict."""
    raw = read_table(path)
    cols, opts = columns or Columns(), options or AuditOptions()
    result = run_audit(prepare(raw, cols), opts, provenance=make_provenance(path, cols, opts, len(raw)))
    write_report(result, out, source=Path(path).name)
    return result


def make_provenance(path: str | Path, columns: Columns, options: AuditOptions, rows: int, args: Any = None) -> dict:
    """What produced an audit: package version, git sha (if the package sits in a git checkout), input sha256, column mapping,
    options, seed, row count and UTC time. Put in the JSON and the HTML so the artifact ties to one input and one code version."""
    import dataclasses
    import datetime
    import hashlib
    import subprocess

    from .. import __version__

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    try:
        sha = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        sha = None
    opts = dataclasses.asdict(options)
    if args is not None:
        opts["unlabelled"] = getattr(args, "unlabelled", "drop")
    return {
        "fraudkernel_version": __version__,
        "git_sha": sha,
        "input_file": Path(path).name,
        "input_sha256": h.hexdigest(),
        "input_rows": rows,
        "columns": dataclasses.asdict(columns),
        "options": opts,
        "seed": options.seed,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
