"""Every real paper folder under research/papers passes the contract, and the template itself does."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from fraudkernel.cli import main

REPO = Path(__file__).resolve().parents[2]
PAPERS = REPO / "research" / "papers"
IDS = sorted(p.name for p in PAPERS.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))
LIMIT = "600"  # a heavy detector may need longer than the 60 s contributors are asked to meet when the box is busy


@pytest.mark.parametrize("pid", IDS)
def test_real_folder_passes_the_contract(pid, capsys):
    code = main(["papers", "check", pid, "--root", str(REPO), "--json", "--time-limit", LIMIT])
    rep = json.loads(capsys.readouterr().out)
    if rep.get("missing_module") == "torch":
        pytest.skip("torch is not installed in this environment")
    failed = [f"{s['name']}: {s['detail']}" for s in rep["steps"] if s["status"] == "fail"]
    assert code == 0 and not failed, failed
    assert rep["warnings"] == []


def test_every_folder_lists_as_ok(capsys):
    assert main(["papers", "list", "--root", str(REPO), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows] == IDS
    assert [r["id"] for r in rows if r["status"] != "ok"] == []


def test_template_materialised_passes(tmp_path, capsys):
    shutil.copytree(PAPERS / "_template", tmp_path / "research" / "papers" / "_template")
    assert main(["papers", "new", "demo", "--paradigm", "anomaly", "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["papers", "check", "demo", "--root", str(tmp_path), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True and len(rep["warnings"]) == 1 and "placeholder" in rep["warnings"][0]
    yml = tmp_path / "research" / "papers" / "demo" / "paper.yaml"
    text = yml.read_text()
    for old, new in [
        ("Starter detector (replace with the paper's title)", "A Demo Detector"),
        ("Replace Me", "Ada Lovelace"),
        ("10.0000/replace-me", "10.1234/demo.2024"),
    ]:
        assert old in text
        text = text.replace(old, new)
    yml.write_text(text)
    assert main(["papers", "check", "demo", "--root", str(tmp_path), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True and rep["warnings"] == []
