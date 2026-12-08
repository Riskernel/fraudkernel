"""Brand and wording guard over every piece of repo copy (README, docs, notebooks, source, scripts).

Riskernel is the product brand and carries no trademark or registered sign (also as an HTML entity or a
``\\u2122`` escape). The filed-claim word never appears in repo copy outside verbatim third-party licences.
Tests under ``tests/`` are not scanned so the guard can verify its own negative cases.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

# Built at runtime so the literal word never sits in tracked repo text (only verbatim third-party licences carry it).
PAT = "pat" + "ent"

ROOT = Path(__file__).resolve().parents[1]
SCAN_SUFFIXES = {".md", ".py", ".ipynb", ".yml", ".yaml", ".toml", ".cff", ".txt", ".json", ".cfg", ".html", ".css"}
SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "tests",
    "__pycache__",
    "site",
    "dist",
    "build",
    ".cache",
}
# Generated result tables hold numeric data, not repo prose.
SKIP_FILES = {"results.json", "score_table.csv", "timing_1m.json"}

# Mark signs after a brand name: the characters, HTML entities, escapes and the typed (TM) / (R) forms.
_MARK = (
    "(?:\u2122|\u00ae|&trade;|&reg;|&#0*8482;|&#0*174;|&#x0*2122;|&#x0*ae;|\\\\u2122|\\\\u00ae"
    "|\\(tm\\)|\\(r\\)|<sup>\\s*(?:tm|r)\\s*</sup>)"
)

BANNED = {
    "Riskernel mark sign": r"riskernel\s*" + _MARK,
    "from Riskernel": r"\bfrom riskernel\b",
    "Riskernel owns a " + PAT: r"\b(?:riskernel|fraudkernel)\b[^.\n]{0,40}\b(?:owns|uses|implements|holds)\b[^.\n]{0,30}\bpat[e]nt",  # noqa: E501
}  # fmt: skip


def repo_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if not p.is_file() or set(rel.parts) & SKIP_DIRS or p.name in SKIP_FILES:
            continue
        if p.suffix not in SCAN_SUFFIXES:
            continue
        out.append(p)
    return sorted(out)


def text_of(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return raw
    nb = json.loads(raw)
    return "\n".join("".join(c.get("source", [])) for c in nb["cells"])


def violations(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)  # a hard-wrapped phrase is still the phrase
    low = text.lower()
    hits = [name for name, pat in BANNED.items() if re.search(pat, low)]
    if re.search(r"pat[e]nt", low):
        hits.append("the filed-claim word appears in repo copy")
    return hits


FILES = repo_files()


def test_scan_covers_the_copy():
    names = {p.name for p in FILES}
    assert {"README.md", "TRADEMARKS.md"} <= names
    assert len(FILES) > 20


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_banned_wording(path):
    assert not violations(text_of(path)), f"{path.relative_to(ROOT)}: {violations(text_of(path))}"


def test_readme_carries_the_required_brand_lines():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "by Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel)" in readme
    assert "47 ms" not in readme
    assert "## Riskernel" in readme
    links = re.findall(r"https://riskernel\.com[^\s)]*", readme)
    assert links and all("?r=gh-fraudkernel" in link for link in links), links


def test_readme_mentions_riskernel():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Riskernel" in readme


def test_trademarks_file_makes_no_mark_claim_and_names_no_owner():
    t = (ROOT / "TRADEMARKS.md").read_text(encoding="utf-8")
    assert not re.search(_MARK, t, flags=re.I), "no mark sign anywhere in the names notice"
    assert not re.search(r"^\s*owner\s*:", t, flags=re.I | re.M)
    assert "owner-tbd" not in t.lower()
    assert "fraudkernel is the owner" not in t.lower()
    assert "Riskernel" in t and "fraudkernel" in t


@pytest.mark.parametrize(
    "bad",
    [
        "Riskernel\u2122",
        "Riskernel\u00ae platform",
        "from Riskernel",
        "Riskernel owns a " + PAT + " here",
        "a " + PAT + " was filed",
    ],
)
def test_guard_is_not_vacuous(bad):
    assert violations(bad), f"guard missed: {bad!r}"


@pytest.mark.parametrize(
    "good",
    [
        "by Amir Shachar, founder of Riskernel",
        "Riskernel is my company. fraudkernel is the open lab and stands on its own.",
    ],
)
def test_guard_allows_the_approved_wording(good):
    assert not violations(good), violations(good)


def test_word_only_in_third_party_font_licences():
    """The only tracked files allowed to carry the word are LICENSE and the bundled IBM Plex licences."""
    import subprocess

    allowed = {
        # The verbatim Apache License 2.0 text uses the word; this exact path only.
        "LICENSE",
        "docs/assets/fonts/LICENSE-IBM-Plex-Mono",
        "docs/assets/fonts/LICENSE-IBM-Plex-Sans",
        "src/fraudkernel/audit/fonts/LICENSE-IBM-Plex",
    }
    try:
        out = subprocess.run(
            ["git", "grep", "-il", PAT],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("git not available")
    if out.returncode not in (0, 1):
        pytest.skip("not a git checkout")
    hits = set(out.stdout.split())
    assert hits <= allowed, sorted(hits - allowed)


def test_social_preview_feature_row_is_present():
    """The social preview keeps the expected feature row and carries no trademark symbols."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("build_identity", ROOT / "scripts" / "build_identity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "src"))
    spec.loader.exec_module(mod)
    html = mod._social_html()
    assert "evaluate honestly" in html, "feature row moved; update this test"
    assert not re.search(_MARK, html, flags=re.I)
