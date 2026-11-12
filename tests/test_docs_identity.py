"""Guards for the docs site and the identity assets: one palette, a 1280x640 preview, brand wording, strict build."""

from __future__ import annotations

import importlib.util
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

# Built at runtime so the literal word never sits in tracked repo text (only the
# third-party IBM Plex licence files may carry it).
PAT = "pat" + "ent"

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BRAND = DOCS / "assets" / "brand"

pytest.importorskip("matplotlib", reason="fraudkernel.viz needs the viz extra; the identity script imports its palette")


def _identity():
    spec = importlib.util.spec_from_file_location("build_identity", ROOT / "scripts" / "build_identity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_identity"] = mod
    spec.loader.exec_module(mod)
    return mod


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    return struct.unpack(">II", data[16:24])


def test_identity_assets_match_the_one_palette():
    assert _identity().check() == []


def test_identity_check_catches_a_drifted_colour(tmp_path, monkeypatch):
    """Break the exact thing the guard catches: one token in the committed CSS no longer matches the palette."""
    mod = _identity()
    drifted = tmp_path / "tokens.css"
    drifted.write_text((DOCS / "stylesheets" / "tokens.css").read_text().replace(mod.PALETTE["red"], "#000000"))
    monkeypatch.setattr(mod, "TOKENS", drifted)
    assert any("tokens.css" in p for p in mod.check())


def test_extra_css_reads_tokens_not_hex_literals_for_brand_colours():
    css = (DOCS / "stylesheets" / "extra.css").read_text()
    mod = _identity()
    for name in ("ink", "red", "blue", "surface"):
        assert mod.PALETTE[name] not in css, f"extra.css hard-codes the {name} hex instead of var(--fl-{name})"
    assert '@import url("tokens.css")' in css


def test_social_preview_is_1280_by_640():
    assert _png_size(BRAND / "social-preview.png") == (1280, 640)


def test_wordmark_pngs_exist_and_are_not_blank():
    for name in ("wordmark.png", "wordmark-dark.png"):
        w, h = _png_size(BRAND / name)
        assert (w, h) == (520, 120)
        assert (BRAND / name).stat().st_size > 1500


REQUIRED_PAGES = [
    "concepts.md", "scenarios.md", "evaluation.md", "algogen.md", "cases.md", "api.md", "glossary.md", "faq.md",
    "roadmap.md", "contributing.md",
]  # fmt: skip


def test_required_pages_exist_and_are_in_the_nav():
    nav = (ROOT / "mkdocs.yml").read_text()
    for page in REQUIRED_PAGES:
        assert (DOCS / page).exists(), page
        assert page in nav, f"{page} is not in mkdocs.yml nav"


def test_every_recipe_section_says_what_it_does_not_prove():
    text = (DOCS / "algogen.md").read_text()
    sections = re.split(r"^## ", text, flags=re.M)
    recipes = [s for s in sections if re.match(r"R[123]\.", s)]
    assert len(recipes) == 3
    for s in recipes:
        assert "What this does not prove" in s, s.splitlines()[0]


def test_every_scenario_has_a_diagram():
    from fraudkernel.sim import list_scenarios

    text = (DOCS / "scenarios.md").read_text()
    for name in list_scenarios():
        section = text.split(f"## `{name}`", 1)[1].split("\n## ", 1)[0]
        assert "```mermaid" in section, f"no diagram for {name}"


def _doc_files() -> list[Path]:
    return [p for p in DOCS.rglob("*.md") if "notebooks" not in p.parts]


def test_docs_brand_wording():
    """Algogen is a field name (method or category term): no mark sign, never a product or company name; no filed-claim word."""
    mark = r"(?:\u2122|\u00ae|&trade;|&reg;|&#0*8482;|&#0*174;|&#x0*2122;|&#x0*ae;)"
    product = r"\balgogen,?\s+(?:inc|llc|ltd|corp|company|engine|platform|product|api|sdk|app|service)\b|\b(?:by|from) algogen\b"
    for p in _doc_files():
        text = p.read_text()
        assert not re.search(r"(?:algogen|riskernel)\s*" + mark, text, re.I), f"{p.name}: mark sign on a brand name"
        assert not re.search(product, text, re.I), f"{p.name}: Algogen used as a product or company name"
        assert "algorithm + generator" not in text.lower(), p
        assert not re.search(r"semi-discrete|detachment", text, re.I), p
        assert not re.search(r"pat[e]nt", text, re.I), f"{p.name}: the filed-claim word in repo copy"


def test_docs_links_to_riskernel_carry_the_referral_token():
    for p in _doc_files():
        for url in re.findall(r"https://riskernel\.com[^\s)>\"]*", p.read_text()):
            assert "?r=gh-fraudkernel" in url, f"{p.name}: {url}"


@pytest.mark.skipif(
    importlib.util.find_spec("mkdocstrings") is None or importlib.util.find_spec("mkdocs_jupyter") is None,
    reason="needs the docs extra (pip install 'fraudkernel[docs]'); CI's docs job builds the site",
)
def test_mkdocs_build_strict(tmp_path):
    cmd = [sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(tmp_path / "site")]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    site = tmp_path / "site"
    assert (site / "concepts" / "index.html").exists()
    # The footer carries the byline link, so every generated page has the referral token (repo hard rule).
    pages = [p for p in site.rglob("*.html") if p.name != "404.html"]
    assert len(pages) >= 20, f"only {len(pages)} pages built"
    missing = sorted(str(p.relative_to(site)) for p in pages if "riskernel.com/?r=gh-fraudkernel" not in p.read_text())
    assert not missing, f"pages without the Riskernel referral link: {missing}"


def test_site_footer_carries_the_riskernel_byline_link():
    """Cheap config-level guard (the full-site check needs the docs extra): the copyright footer links Riskernel."""
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)
    copyright_ = yaml.load((ROOT / "mkdocs.yml").read_text(), Loader=_Loader)["copyright"]
    assert 'href="https://riskernel.com/?r=gh-fraudkernel"' in copyright_
    assert "founder of" in copyright_ and "from Riskernel" not in copyright_
    assert PAT not in copyright_.lower()


def test_audit_report_uses_only_palette_colours():
    """The audit report charts and page must take every colour from the one palette (no private hex codes)."""
    import re

    from fraudkernel._palette import PALETTE

    allowed = {v.lower() for v in PALETTE.values()}
    audit = ROOT / "src" / "fraudkernel" / "audit"
    stray = {}
    for f in [*audit.glob("*.py"), audit / "template.html"]:
        text = f.read_text()
        found = {h.lower() for h in re.findall(r"(?<!&)#[0-9a-fA-F]{6}\b|(?<!&)#[0-9a-fA-F]{3}\b", text)} - allowed
        if found:
            stray[f.name] = sorted(found)
    assert not stray, f"hex colours outside fraudkernel PALETTE: {stray}"


def test_audit_report_embeds_palette_and_plex_stack():
    from fraudkernel._palette import PALETTE
    from fraudkernel.audit import report

    assert PALETTE["red"] in report._ROOT_VARS and "IBM Plex Sans" in report._ROOT_VARS
