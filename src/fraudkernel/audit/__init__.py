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
    """Read ``path`` (Parquet, CSV or JSONL), run the audit, write the HTML report to ``out``; return the result dict."""
    raw = read_table(path)
    cols, opts = columns or Columns(), options or AuditOptions()
    result = run_audit(prepare(raw, cols), opts, provenance=make_provenance(path, cols, opts, len(raw)))
    write_report(result, out, source=Path(path).name)
    return result


def _git_state(cwd: Path) -> tuple[str | None, bool]:
    """(HEAD sha, whether tracked files differ from HEAD) for the checkout at ``cwd``; (None, False) outside git.

    Untracked files are ignored on purpose, so the report files an audit writes cannot mark its own run dirty.
    """
    import subprocess

    def run(*cmd: str) -> str:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=5, check=False).stdout.strip()

    try:
        sha = run("git", "rev-parse", "HEAD") or None
        dirty = bool(sha) and bool(run("git", "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return None, False
    return sha, dirty


def make_provenance(
    path: str | Path | None,
    columns: Columns,
    options: AuditOptions,
    rows: int,
    args: Any = None,
    *,
    source: str | None = None,
    digest: str | None = None,
) -> dict:
    """What produced an audit: package version, git sha (if the package sits in a git checkout; suffixed "-dirty", with ``git_dirty`` true, when tracked files differ from HEAD), input sha256, column mapping,
    options, seed, row count and UTC time. Put in the JSON and the HTML so the artifact ties to one input and one code version.

    With no file (the ``--demo`` table), pass ``path=None`` plus ``source`` (the label shown as the input) and ``digest`` (a hash of the table)."""
    import dataclasses
    import datetime
    import hashlib

    from .. import __version__

    if path is None:
        input_file, input_sha = source or "in-memory table", digest
    else:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        input_file, input_sha = Path(path).name, h.hexdigest()
    sha, dirty = _git_state(Path(__file__).resolve().parent)
    if sha and dirty:
        sha += "-dirty"
    opts = dataclasses.asdict(options)
    if args is not None:
        opts["unlabelled"] = getattr(args, "unlabelled", "drop")
    return {
        "fraudkernel_version": __version__,
        "git_sha": sha,
        "git_dirty": dirty,
        "input_file": input_file,
        "input_sha256": input_sha,
        "input_rows": rows,
        "columns": dataclasses.asdict(columns),
        "options": opts,
        "seed": options.seed,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
