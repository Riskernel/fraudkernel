"""Audit provenance marks a dirty git tree: sha gets a "-dirty" suffix and git_dirty is true, in JSON and HTML."""

from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

import fraudkernel.audit as audit
from fraudkernel.audit import AuditOptions, Columns, make_provenance, prepare, render_report, run_audit


def _git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_git_state_clean_dirty_and_outside_git(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("one")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    sha, dirty = audit._git_state(tmp_path)
    assert sha and len(sha) == 40 and dirty is False
    (tmp_path / "untracked.txt").write_text("x")  # untracked output files must not count as dirty
    assert audit._git_state(tmp_path)[1] is False
    (tmp_path / "a.txt").write_text("two")  # a tracked change does
    sha2, dirty2 = audit._git_state(tmp_path)
    assert sha2 == sha and dirty2 is True


def test_provenance_marks_dirty_in_json_and_html(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "event_time": pd.date_range("2026-01-01", periods=n, freq="h"),
            "score": rng.random(n),
            "label": (rng.random(n) < 0.05).astype(int),
            "amount": rng.uniform(5, 100, n),
        }
    )
    path = tmp_path / "s.parquet"
    df.to_parquet(path)
    cols = Columns(label="label", time="event_time", label_time=None)
    opts = AuditOptions(n_boot=10)
    for state, expect_dirty in (("clean", False), ("dirty", True)):
        monkeypatch.setattr(audit, "_git_state", lambda _cwd, s=state: ("a" * 40, s == "dirty"))
        prov = make_provenance(path, cols, opts, len(df))
        assert prov["git_dirty"] is expect_dirty
        assert prov["git_sha"] == ("a" * 40 + ("-dirty" if expect_dirty else ""))
    res = run_audit(prepare(df, cols), opts, provenance=prov)
    assert res["provenance"]["git_sha"].endswith("-dirty")
    html = render_report(res)
    assert "-dirty" in html and "git_dirty" in html


def test_provenance_without_git(tmp_path, monkeypatch):
    path = tmp_path / "s.csv"
    path.write_text("a\n1\n")
    monkeypatch.setattr(audit, "_git_state", lambda _cwd: (None, False))
    prov = make_provenance(path, Columns(), AuditOptions(), 1)
    assert prov["git_sha"] is None and prov["git_dirty"] is False
