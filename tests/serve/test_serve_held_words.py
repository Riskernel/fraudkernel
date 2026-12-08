"""No held word appears in any file this feature adds (words are built at run time so this file passes too)."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HELD = [
    "algo" + "gen",
    "cass" + "ette",
    "propo" + "ser",
    "ho" + "lm",
    "wil" + "son",
    "sea" + "ling",
    "adjudi" + "cat",
    "pat" + "ent",
    "break" + "-even",
    "decision " + "ledger",
    "admission " + "cert",
]
SUFFIXES = {".py", ".html", ".css", ".js", ".md", ".yml", ".yaml", ".txt", ".example", ""}


def new_files() -> list[Path]:
    roots = [ROOT / "src/fraudkernel/serve", ROOT / "deploy", ROOT / "tests/serve"]
    files = [p for r in roots for p in r.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT / "src/fraudkernel/_cli_serve.py", ROOT / ".dockerignore", ROOT / "docs/serve.md"]
    return sorted(f for f in files if f.exists() and f.suffix in SUFFIXES)


def test_there_are_files_to_check():
    names = {f.name for f in new_files()}
    assert {"app.py", "htmx.min.js", "Dockerfile", "docker-compose.yml", "serve.md", "_cli_serve.py"} <= names


@pytest.mark.parametrize("path", new_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_held_word(path):
    text = path.read_text(encoding="utf-8", errors="replace").lower()
    assert not [w for w in HELD if w in text]
