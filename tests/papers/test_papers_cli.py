"""The paper hub CLI: new, check and list on a folder tree built in a temporary directory."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from fraudkernel.cli import main

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "research" / "papers" / "_template"
HELD = "pat" + "ent"  # a word the scan must refuse; built at run time so this file does not hold it
SERIALISER = "pick" + "le"


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """A repository root holding only the real template."""
    shutil.copytree(TEMPLATE, tmp_path / "research" / "papers" / "_template")
    return tmp_path


def _run(capsys, *argv: str) -> tuple[int, Any]:
    code = main(list(argv))
    out = capsys.readouterr().out
    lines = out.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(("{", "["))), None)
    return code, (json.loads("\n".join(lines[start:])) if start is not None else {})


def _new(root: Path, pid: str = "starter", paradigm: str = "tabular") -> Path:
    assert main(["papers", "new", pid, "--paradigm", paradigm, "--root", str(root)]) == 0
    return root / "research" / "papers" / pid


def _steps(report: Any) -> dict[str, dict[str, Any]]:
    return {s["name"]: s for s in report["steps"]}


def test_new_check_list_roundtrip(root, capsys):
    code, doc = _run(capsys, "papers", "new", "starter", "--paradigm", "tabular", "--root", str(root), "--json")
    assert code == 0 and doc["id"] == "starter"
    folder = root / "research" / "papers" / "starter"
    assert "__ID__" not in (folder / "paper.yaml").read_text()
    assert "__" not in (folder / "detector.py").read_text().replace("__init__", "").replace("__future__", "")

    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    assert code == 0 and rep["ok"] is True and rep["exit_code"] == 0
    assert len(rep["warnings"]) == 1 and "placeholder" in rep["warnings"][0]  # an untouched template says so
    steps = _steps(rep)
    assert list(steps) == [
        "files",
        "meta",
        "citation",
        "text_scan",
        "source_scan",
        "import",
        "contract",
        "determinism",
        "save_load",
        "speed",
    ]
    assert {s["status"] for s in steps.values()} == {"pass"}

    code, rows = _run(capsys, "papers", "list", "--root", str(root), "--json")
    assert code == 0 and [r["id"] for r in rows] == ["starter"]
    assert rows[0]["paradigm"] == "tabular" and rows[0]["verified"] is False and rows[0]["status"] == "ok"


def test_new_refuses_overwrite_and_bad_names(root, capsys):
    _new(root)
    assert main(["papers", "new", "starter", "--paradigm", "tabular", "--root", str(root)]) == 2
    capsys.readouterr()
    assert main(["papers", "new", "Bad-Id", "--paradigm", "tabular", "--root", str(root)]) == 2
    with pytest.raises(SystemExit) as exc:
        main(["papers", "new", "other", "--paradigm", "not_a_paradigm", "--root", str(root)])
    assert exc.value.code == 2
    code, doc = _run(capsys, "papers", "new", "starter", "--paradigm", "graph", "--root", str(root), "--json")
    assert code == 2 and doc["error"] == "usage"


def test_unknown_id_is_a_usage_error(root, capsys):
    assert main(["papers", "check", "no_such_paper", "--root", str(root)]) == 2
    assert "no paper folder" in capsys.readouterr().err


def test_empty_hub_lists_nothing(root, capsys):
    code, rows = _run(capsys, "papers", "list", "--root", str(root), "--json")
    assert code == 0 and rows == []


def test_held_word_in_readme_fails_text_scan(root, capsys):
    folder = _new(root)
    with (folder / "README.md").open("a", encoding="utf-8") as fh:
        fh.write(f"\nRecorded {HELD} responses.\n")
    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    assert code == 3 and rep["ok"] is False and rep["exit_code"] == 3
    assert _steps(rep)["text_scan"]["status"] == "fail"


def test_id_must_equal_folder_name(root, capsys):
    folder = _new(root)
    p = folder / "paper.yaml"
    p.write_text(p.read_text().replace("id: starter", "id: other", 1))
    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    steps = _steps(rep)
    assert code == 3 and steps["meta"]["status"] == "fail"
    assert steps["contract"]["status"] == "skip"


def test_missing_file_fails_files_step(root, capsys):
    folder = _new(root)
    (folder / "CITATION.bib").unlink()
    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    steps = _steps(rep)
    assert code == 3 and steps["files"]["status"] == "fail" and "CITATION.bib" in steps["files"]["detail"]
    assert steps["contract"]["status"] == "skip"


def test_executable_serialiser_import_fails_source_scan(root, capsys):
    folder = _new(root)
    d = folder / "detector.py"
    d.write_text(d.read_text().replace("import numpy as np", f"import {SERIALISER}\nimport numpy as np", 1))
    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    assert code == 3 and _steps(rep)["source_scan"]["status"] == "fail"


def test_unallowed_save_suffix_fails_save_load(root, capsys):
    folder = _new(root)
    d = folder / "detector.py"
    extra = (
        "    def save(self, path):\n"
        "        out = super().save(path)\n"
        "        (out / 'weights.bin').write_bytes(b'x')\n"
        "        return out\n\n"
        "    def _get_state(self)"
    )
    d.write_text(d.read_text().replace("    def _get_state(self)", extra, 1))
    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    steps = _steps(rep)
    assert code == 3 and steps["save_load"]["status"] == "fail" and ".bin" in steps["save_load"]["detail"]
    assert steps["determinism"]["status"] == "pass"


def test_nondeterministic_detector_fails_determinism(root, capsys):
    folder = _new(root)
    d = folder / "detector.py"
    old = "return ((filled - self._centre) / self._scale) @ self._weight"
    new = old + " + np.random.default_rng().normal(size=len(filled)) * 1e-6"
    text = d.read_text()
    assert old in text
    d.write_text(text.replace(old, new, 1))
    code, rep = _run(capsys, "papers", "check", "starter", "--root", str(root), "--json")
    steps = _steps(rep)
    assert code == 3 and steps["contract"]["status"] == "pass" and steps["determinism"]["status"] == "fail"


def test_time_limit_is_a_parameter(root, capsys):
    _new(root)
    code, rep = _run(capsys, "papers", "check", "starter", "--time-limit", "0.0001", "--root", str(root), "--json")
    steps = _steps(rep)
    assert code == 3 and steps["speed"]["status"] == "fail" and "limit" in steps["speed"]["detail"]
    assert all(s["status"] == "pass" for n, s in steps.items() if n != "speed")


def test_check_accepts_a_folder_path(root, capsys):
    folder = _new(root)
    code, rep = _run(capsys, "papers", "check", str(folder), "--json")
    assert code == 0 and rep["paper"] == "starter"
