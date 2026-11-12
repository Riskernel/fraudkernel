"""Guards on what the algogen package may contain: brand wording, cassette provenance, held recipes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat
import pytest

from fraudkernel.algogen import CASSETTE_DIR, list_recipes
from fraudkernel.algogen.demo import CASSETTES

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "src" / "fraudkernel" / "algogen"
NOTEBOOKS = sorted((ROOT / "notebooks").glob("algogen_r*.ipynb"))
SCANNED = [*PKG.glob("*.py"), *CASSETTE_DIR.glob("*.json"), *NOTEBOOKS, ROOT / "scripts" / "record_algogen_cassettes.py",
           ROOT / "scripts" / "build_algogen_notebooks.py"]  # fmt: skip

# Brand rule (Amir, card Q236, 2026-11-11): Algogen is a field name used as a method or category term. Plural and "an Algogen"
# are fine; a mark sign (character, HTML entity or escape), use as a product or company name, and a "Powered by" or "Engine"
# label are not (Algogen appears only inside explanatory sentences, 2026-11-11). The fuller regex list
# lives in tests/test_brand_guard.py.
_MARK = r"(?:\u2122|\u00ae|&trade;|&reg;|&#0*8482;|&#0*174;|&#x0*2122;|&#x0*ae;|\\u2122|\\u00ae)"
BANNED = [
    r"algogen\s*" + _MARK, r"riskernel\s*" + _MARK,
    r"\balgogen,?\s+(?:inc|llc|ltd|corp|company|engine|platform|product|api|sdk|app|service)\b", r"\b(?:by|from) algogen\b",
    r"\bpowered\s+by\s+(?:the\s+)?algogens?\b", r"\balgogens?\s+engines?\b",
    r"algorithm \+ generator", r"\bpat[e]nt", r"semi-discrete", r"\bdetachment\b", r"what is an algogen",
]  # fmt: skip


def text_of(path: Path) -> str:
    if path.suffix == ".ipynb":
        nb = nbformat.read(path, 4)
        return "\n".join(c.source for c in nb.cells)
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", SCANNED, ids=lambda p: p.name)
def test_brand_and_filed_claim_wording_guard(path):
    low = text_of(path).lower()
    hits = [b for b in BANNED if re.search(b, low)]
    assert not hits, f"{path.name}: {hits}"


def test_no_mark_sign_on_algogen_in_any_notebook():
    assert NOTEBOOKS, "recipe notebooks missing"
    for nb in NOTEBOOKS:
        assert not re.search(r"algogen\s*" + _MARK, text_of(nb).lower()), nb.name


def test_no_closed_mechanisms_in_prompts_or_code():
    closed = [
        "sealed snapshot",
        "admission certificate",
        "freeze manifest",
        "read log",
        "e-process",
        "federat",
        "decision ledger",
    ]
    for path in SCANNED:
        low = text_of(path).lower()
        assert not [c for c in closed if c in low], (path.name, closed)


def test_only_open_recipes_are_registered():
    # R4 to R6 are class (c) and live on a held branch: their modules may exist here, but they are never in the
    # registry or the package exports. Main keeps the stricter line: no r5 or r6 file at all.
    ids = [r.id for r in list_recipes()]
    assert ids == ["R1", "R2", "R3"]
    assert not list(PKG.glob("*class_c*"))
    import fraudkernel.algogen as A

    assert not {"run_r5", "run_r6", "check_narrative", "validate_variant"} & set(A.__all__)


@pytest.mark.parametrize("key", sorted(CASSETTES))
def test_cassettes_record_the_gateway_and_cost_nothing_extra(key):
    raw = json.loads(CASSETTES[key].read_text(encoding="utf-8"))
    meta = raw["meta"]
    assert meta["base_url"].startswith("http://127.0.0.1:") and meta["model"] == "claude-sonnet-5-5"
    assert "490" in meta["note"] and raw["entries"]
    for e in raw["entries"].values():
        assert e["text"] and e["prompt"]
    blob = json.dumps(raw)
    assert "sk-" not in blob and "Bearer" not in blob


def test_recipe_notebooks_exist_for_each_recipe():
    for r in list_recipes():
        assert (ROOT / r.notebook).exists(), r.notebook


def test_llm_extra_declared_and_core_deps_unchanged():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"^llm = \[.*anthropic.*openai.*\]", text, re.M)
    core = re.search(r"^dependencies = \[(.*)\]", text, re.M).group(1)
    assert "anthropic" not in core and "openai" not in core
