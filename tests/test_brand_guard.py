"""Brand and wording guard over every piece of repo copy (README, docs, notebooks, source, scripts).

Rules come from the repo's hard content rules: Algogen is a brand and never a noun; the only allowed use of the
the filed-claim word never appears in repo copy and Riskernel never owns, uses or implements one; the trademark owner is
recorded in TRADEMARKS.md. Tests under ``tests/`` are not scanned: they have to spell the banned phrases.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INVENTOR_LINE = "named inventor on 12 " + "pat" + "ent filings"  # no longer allowed anywhere in repo copy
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
    ".claude",
    ".forge-handoff",
    ".cache",
}
# Recorded LLM responses and generated result tables hold data, not repo prose; the algogen hygiene test scans cassettes.
# CLAUDE.md is the agent rulebook: it has to quote the banned phrases it forbids, the same reason tests/ is not scanned.
SKIP_FILES = {"results.json", "score_table.csv", "timing_1m.json", "CLAUDE.md"}

BANNED = {
    "algogen as a singular noun": r"\b(?:an|the|one|each|every|this|that) algogen\b(?![™_.\w(-])(?! engine)",
    "algogen plural": r"\balgogens\b",
    "algogen is/are": r"\balgogen (?:is|are)\b",
    "definition": r"algorithm\s*\+\s*generator|algorithm[- ]plus[- ]generator",
    "algogens.org wording": r"what is an algogen",
    "closed math": r"semi-discrete",
    "detachment": r"\bdetachment\b",
    "from Riskernel": r"\bfrom riskernel\b",
    "Riskernel owns a patent": r"\b(?:riskernel|fraudkernel)\b[^.\n]{0,40}\b(?:owns|uses|implements|holds)\b[^.\n]{0,30}\bpat[e]nt",  # noqa: E501
}  # fmt: skip


def repo_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if not p.is_file() or set(rel.parts) & SKIP_DIRS or p.name in SKIP_FILES:
            continue
        if "cassettes" in rel.parts or p.suffix not in SCAN_SUFFIXES:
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
    # Algogen with a capital A is the brand: it must be followed by the trademark sign or the word "engine".
    for m in re.finditer(r"\bAlgogen\b(?!™)(?! engine)", text):
        hits.append(f"unmarked brand use at offset {m.start()}: {text[m.start() : m.start() + 30]!r}")
    return hits


FILES = repo_files()


def test_scan_covers_the_copy():
    names = {p.name for p in FILES}
    assert {"README.md", "TRADEMARKS.md"} <= names
    assert len(FILES) > 20


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_banned_wording(path):
    assert not violations(text_of(path)), f"{path.relative_to(ROOT)}: {violations(text_of(path))}"


def test_first_brand_use_carries_the_trademark_sign():
    for path in FILES:
        if path.suffix not in {".md", ".ipynb"}:
            continue
        t = text_of(path)
        # a file may name the lowercase module path first (fraudkernel.algogen); the prose brand still needs the sign
        brand = re.search(r"Algogen", t)
        if brand:
            assert t[brand.start() : brand.start() + 8] == "Algogen™", f"{path.relative_to(ROOT)}: first brand use unmarked"


def test_readme_carries_the_required_brand_lines():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "by Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel)" in readme
    assert INVENTOR_LINE not in readme
    assert "47 ms" not in readme
    assert "## Algogen™ and Riskernel" in readme
    links = re.findall(r"https://riskernel\.com[^\s)]*", readme)
    assert links and all("?r=gh-fraudkernel" in link for link in links), links


def test_trademarks_file_names_an_owner_or_the_tbd_marker():
    t = (ROOT / "TRADEMARKS.md").read_text(encoding="utf-8")
    assert "Algogen™" in t
    assert "\u00ae" not in t, "no registration is claimed"
    assert "OWNER-TBD" in t or re.search(r"^Owner: (?!OWNER-TBD).+", t, flags=re.MULTILINE)


@pytest.mark.parametrize(
    "bad",
    [
        "An algogen proposes rules.",
        "algogens are great",
        "Algogen = algorithm + generator",
        "What is an AlgoGen?",
        "Algogen proposes things",
        "from Riskernel",
        "Riskernel owns a patent here",
        "a patent was filed",
        "uses Semi-Discrete Calculus",
        "the algogen proposes",
    ],
)
def test_guard_is_not_vacuous(bad):
    assert violations(bad), f"guard missed: {bad!r}"


@pytest.mark.parametrize(
    "good",
    [
        "Algogen™ recipes propose; code decides.",
        "the Algogen engine",
        "import fraudkernel.algogen",
        "notebooks/algogen_r1_rule_proposer.ipynb",
    ],
)
def test_guard_allows_the_approved_wording(good):
    assert not violations(good), violations(good)
