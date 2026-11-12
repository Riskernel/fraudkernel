"""Brand and wording guard over every piece of repo copy (README, docs, notebooks, source, scripts).

Rules come from the repo's hard content rules (Amir, card Q236, 2026-11-11): Algogen is the name of a field, a method or
category term. "Algogens", "an Algogen" and "Algogen recipes" are fine. It never carries a trademark or registered sign
(also as an HTML entity or a ``\\u2122`` escape), and it is never the name of a product or company (see PRODUCT_NAME below).
It appears only inside explanatory sentences, never as a badge, tagline, logo line or "Powered by" style label (rule
tightened 2026-11-11), so the "Powered by" and "... Engine" label forms fail the guard (see LABEL below).
Riskernel is the product brand and carries no mark sign either. The filed-claim word never appears in repo copy and
Riskernel never owns, uses or implements one. Tests under ``tests/`` are not scanned: they have to spell the banned phrases.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

# Built at runtime so the literal word never sits in tracked repo text (only the
# third-party IBM Plex licence files may carry it).
PAT = "pat" + "ent"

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

# Mark signs after a brand name: the characters, HTML entities, escapes and the typed (TM) / (R) forms.
_MARK = (
    "(?:\u2122|\u00ae|&trade;|&reg;|&#0*8482;|&#0*174;|&#x0*2122;|&#x0*ae;|\\\\u2122|\\\\u00ae"
    "|\\(tm\\)|\\(r\\)|<sup>\\s*(?:tm|r)\\s*</sup>)"
)
# Algogen used as the name of a product, company or service. Matched on lower-cased text, so "algogens" (plural) and
# "algogen recipes" / "algogen pattern" / "fraudkernel.algogen" never match.
PRODUCT_NAME = (
    r"\balgogen,?\s+(?:inc|llc|ltd|corp|corporation|company|gmbh|labs?|ai|engine|platform|product|api|sdk|app|cloud|suite|service|software|solution)\b"
    r"|\b(?:by|from) algogen\b"
)
# Label-style uses: a "Powered by" line or an "Engine" label, singular or plural, any case. "built on Algogens" inside a
# sentence stays fine, and so does "Riskernel's own engine, built on Algogens" (engine before the word, not after it).
LABEL = r"\bpowered\s+by\s+(?:the\s+)?algogens?\b|\balgogens?\s+engines?\b"

BANNED = {
    "Algogen mark sign": r"algogen\s*" + _MARK,
    "Riskernel mark sign": r"riskernel\s*" + _MARK,
    "Algogen as a product or company name": PRODUCT_NAME,
    "Algogen as a badge or label": LABEL,
    "definition": r"algorithm\s*\+\s*generator|algorithm[- ]plus[- ]generator",
    "algogens.org wording": r"what is an algogen",
    "closed math": r"semi-discrete",
    "detachment": r"\bdetachment\b",
    "from Riskernel": r"\bfrom riskernel\b",
    "Riskernel owns a " + PAT: r"\b(?:riskernel|fraudkernel)\b[^.\n]{0,40}\b(?:owns|uses|implements|holds)\b[^.\n]{0,30}\bpat[e]nt",  # noqa: E501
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
    assert INVENTOR_LINE not in readme
    assert "47 ms" not in readme
    assert "## Algogen and Riskernel" in readme
    links = re.findall(r"https://riskernel\.com[^\s)]*", readme)
    assert links and all("?r=gh-fraudkernel" in link for link in links), links


def test_readme_mentions_algogen_and_riskernel():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"\bAlgogens?\b", readme)
    assert "Riskernel" in readme


def test_trademarks_file_makes_no_algogen_mark_claim_and_names_no_owner():
    t = (ROOT / "TRADEMARKS.md").read_text(encoding="utf-8")
    assert "algogen" not in t.lower(), "TRADEMARKS.md is a plain names notice; Algogen is not a mark"
    assert not re.search(_MARK, t, flags=re.I), "no mark sign anywhere in the names notice"
    assert not re.search(r"^\s*owner\s*:", t, flags=re.I | re.M)
    assert "opsuite" not in t.lower() and "owner-tbd" not in t.lower()
    assert "fraudkernel is the owner" not in t.lower()
    assert "Riskernel" in t and "fraudkernel" in t


@pytest.mark.parametrize(
    "bad",
    [
        "Algogen\u2122 recipes",
        "Algogen\u00ae recipes",
        "Algogen &trade; recipes",
        "Algogen&reg; recipes",
        "Algogen&#8482; recipes",
        "Algogen\\u2122 recipes",
        "Algogen (TM) recipes",
        "Riskernel\u2122",
        "Riskernel\u00ae platform",
        "Algogen Inc",
        "Algogen, Inc.",
        "the Algogen engine",
        "the Algogen platform",
        "an Algogen product",
        "the Algogen API",
        "built by Algogen",
        "from Algogen",
        "Powered by Algogens",
        "Powered by Algogen",
        "POWERED BY ALGOGENS",
        "powered by the Algogen",
        "Algogens Engine",
        "Algogen Engine",
        "the algogens engine",
        "Algogen = algorithm + generator",
        "What is an AlgoGen?",
        "from Riskernel",
        "Riskernel owns a " + PAT + " here",
        "a " + PAT + " was filed",
        "uses Semi-Discrete Calculus",
    ],
)
def test_guard_is_not_vacuous(bad):
    assert violations(bad), f"guard missed: {bad!r}"


@pytest.mark.parametrize(
    "good",
    [
        "An algogen proposes rules.",
        "Algogens are great",
        "Algogen recipes propose; code decides.",
        "built on Algogens",
        "Riskernel's own engine, built on Algogens, is not in this repository.",
        "Riskernel combines algorithmic verification with generative AI, using the 'algogen' framework "
        "described in Amir Shachar's book",
        "the Algogen pattern",
        "an Algogen",
        "by Amir Shachar, founder of Riskernel",
        "import fraudkernel.algogen",
        "notebooks/algogen_r1_rule_proposer.ipynb",
    ],
)
def test_guard_allows_the_approved_wording(good):
    assert not violations(good), violations(good)


def test_word_only_in_third_party_font_licences():
    """The only tracked files allowed to carry the word are the bundled IBM Plex licences."""
    import subprocess

    allowed = {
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


def test_social_preview_feature_row_has_no_algogen_label():
    """The social preview is all labels (wordmark, tagline, feature row, byline): Algogen never appears in it."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("build_identity", ROOT / "scripts" / "build_identity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "src"))
    spec.loader.exec_module(mod)
    html = mod._social_html()
    assert "evaluate honestly" in html, "feature row moved; update this test"
    assert "algogen" not in html.lower()


def test_home_page_feature_cards_and_buttons_carry_no_algogen_label():
    """Card headings and buttons on the docs home page are labels; Algogen stays in their sentences only."""
    text = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert not re.search(r"^\*\*(?=[^*\n]{0,60}\*\*\s*$)[^*\n]*algogen[^*\n]*\*\*\s*$", text, flags=re.I | re.M)
    assert not re.search(r"\[[^\]]*algogen[^\]]*\]\([^)]*\)\{[^}]*md-button", text, flags=re.I)
