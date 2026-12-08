"""Guard: the README Missed Signals map has all twenty episodes, in order, and every row cites only evidence that exists.

Rows are table lines starting with a backticked episode id. Notebook-only rows cite a notebook and no tests/ path;
the other rows cite both a test and a notebook.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EPISODES = [f"{n:03d}" for n in range(1, 21)]
WITH_TESTS = {"002", "003", "005", "006", "007", "011", "012", "013", "014", "017", "019"}
PATH = re.compile(r"`((?:tests|notebooks)/[^`\s]+)`")
EM_DASH = chr(0x2014)


@pytest.fixture(scope="module")
def rows() -> dict[str, str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index("## Missed Signals")
    end = text.index("\n## ", start + 5)
    lines = [ln for ln in text[start:end].splitlines() if re.match(r"^\| `\d{3}` \|", ln)]
    ids = [re.match(r"^\| `(\d{3})`", ln).group(1) for ln in lines]  # type: ignore[union-attr]
    assert ids == EPISODES, ids
    return dict(zip(ids, lines, strict=True))


def test_section_intro_names_the_series(rows):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Missed Signals is the companion video series" in text


def test_twenty_rows_in_order(rows):
    assert list(rows) == EPISODES


def test_every_cited_path_exists(rows):
    for ep, line in rows.items():
        for path in PATH.findall(line):
            assert (ROOT / path).is_file(), (ep, path)


def test_no_row_is_pending(rows):
    assert not any("pending" in line.lower() for line in rows.values())


def test_rows_cite_the_evidence_their_kind_needs(rows):
    for ep, line in rows.items():
        paths = PATH.findall(line)
        assert any(p.startswith("notebooks/") for p in paths), ep
        has_test = any(p.startswith("tests/") for p in paths)
        assert has_test == (ep in WITH_TESTS), (ep, paths)


def test_no_em_dash_in_the_section(rows):
    assert not any(EM_DASH in line for line in rows.values())
