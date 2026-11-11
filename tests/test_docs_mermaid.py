"""Guard: Mermaid diagrams in the docs render as diagrams, offline, from a self-hosted script.

Root cause this guards (found 2026-11-11): mkdocs-material turns ``pre.mermaid`` into an SVG only after it loads
Mermaid, and unless a global ``mermaid`` already exists it fetches ``https://unpkg.com/mermaid@11/dist/mermaid.min.js`` at
view time. Offline, blocked or behind a firewall that fetch fails and the reader sees raw Mermaid source. The repo now
vendors ``docs/assets/js/mermaid/mermaid.min.js`` (MIT, licence beside it) and lists it in ``extra_javascript``; that
script defines the global, so Material never reaches for the CDN.

What this covers (browser-free, on a real ``mkdocs build``): the vendored script, licence and version note exist; the
script is wired on every page that has a diagram and defines the global ``mermaid``; every fenced ``mermaid`` block in
docs/*.md came out as a ``pre.mermaid`` the Material loader consumes; no page ships Mermaid source in any other
container; no page loads a script, stylesheet or font from a remote host; the Material loader still checks for an
existing global before using the CDN; the file stays out of the wheel. What it does not cover: actual rendering in a
browser (done by hand with Playwright against the built site, network blocked, and recorded in the commit).
"""

from __future__ import annotations

import html
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MERMAID_DIR = ROOT / "docs" / "assets" / "js" / "mermaid"
LOCAL_SRC = "assets/js/mermaid/mermaid.min.js"
FENCE = re.compile(r"^```mermaid\s*$", re.M)
PRE_MERMAID = re.compile(r'<pre class="mermaid">.*?</pre>', re.S)
CODE_BLOCK = re.compile(r"<code[^>]*>(.*?)</code>", re.S)
DIAGRAM_START = re.compile(
    r"^\s*(?:(?:flowchart|graph)\s+(?:LR|RL|TB|TD|BT)\b|sequenceDiagram\b|classDiagram\b|stateDiagram(?:-v2)?\b|erDiagram\b|gantt\b|gitGraph\b)"
)
# A remote script or stylesheet (canonical links, the Colab badge image and links to other sites are not assets).
REMOTE_ASSET = re.compile(
    r"""<script\b[^>]*\bsrc=["'](?:https?:)?//[^"']+|<link\b[^>]*\brel=["']?(?:stylesheet|preload|modulepreload)[^>]*\bhref=["'](?:https?:)?//[^"']+""",
    re.I,
)
# A CDN URL for Mermaid in a page. mkdocs-jupyter's notebook pages embed nbconvert's own dormant loader (it imports Mermaid
# from cdnjs only when the page has a ``div.jp-Mermaid`` notebook diagram), so there the guard asserts the loader has
# nothing to load instead.
CDN_WORDS = re.compile(r"(?:unpkg|jsdelivr|cdnjs|cdn)[^\"'\s<>]*mermaid", re.I)


def page_problems(page_html: str) -> list[str]:
    """Problems with one built page; empty means it is wired to render its diagrams from the local script."""
    out: list[str] = []
    diagrams = PRE_MERMAID.findall(page_html)
    rest = PRE_MERMAID.sub("", page_html)
    for m in CODE_BLOCK.finditer(rest):
        text = html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))
        if DIAGRAM_START.match(text):
            out.append(f"raw Mermaid source outside pre.mermaid: {text.strip()[:40]!r}")
    if diagrams and not re.search(rf'<script src="[^"]*{re.escape(LOCAL_SRC)}"', page_html):
        out.append("has a diagram but does not load the local mermaid.min.js")
    out += [f"remote asset: {m.group(0)[:90]}" for m in REMOTE_ASSET.finditer(page_html)]
    if '<div class="jp-Mermaid' in page_html:
        out.append("notebook output has a Mermaid diagram, which nbconvert would render from cdnjs")
    elif 'class="jp-Notebook' not in page_html:
        out += [f"CDN host in page: {m.group(0)}" for m in CDN_WORDS.finditer(rest)]
    return out


def test_vendored_mermaid_ships_with_its_licence_and_is_listed_in_the_config():
    js = MERMAID_DIR / "mermaid.min.js"
    assert js.is_file() and js.stat().st_size > 1_000_000, "vendored mermaid.min.js missing or truncated"
    assert "MIT License" in (MERMAID_DIR / "LICENSE").read_text(), "keep the MIT licence next to the vendored file"
    assert "mermaid 11." in (MERMAID_DIR / "VERSION.txt").read_text()
    tail = js.read_bytes()[-300:].decode("utf-8", "replace")
    assert 'globalThis["mermaid"]' in tail, "the vendored file must define the global that Material checks for"
    cfg = (ROOT / "mkdocs.yml").read_text()
    block = cfg.split("extra_javascript:", 1)[1].split("\n", 3)
    assert LOCAL_SRC in "\n".join(block[:2]), "mkdocs.yml must list the local script in extra_javascript"
    assert not re.search(r"extra_javascript:\s*\n(?:\s*#.*\n)*\s*-\s*https?:", cfg), "no remote script in extra_javascript"
    assert "mermaid" in cfg and "pymdownx.superfences" in cfg


def test_mermaid_is_not_in_the_wheel_or_sdist():
    cfg = (ROOT / "pyproject.toml").read_text()
    assert 'packages = ["src/fraudkernel"]' in cfg, "the wheel must contain src/fraudkernel only"
    assert "docs" not in cfg.split("[tool.hatch.build.targets.wheel]", 1)[1].split("[", 1)[0]
    assert not list((ROOT / "src").rglob("mermaid*")), "no Mermaid file may live under src/ (it would enter the wheel)"


def test_checker_catches_each_failure_it_claims_to_catch():
    """Non-vacuous: the page check fails on raw source, a missing script, a CDN script and a CDN word."""
    good = f'<script src="../{LOCAL_SRC}"></script><pre class="mermaid"><code>flowchart LR\n A --&gt; B</code></pre>'
    assert page_problems(good) == []
    raw = (
        '<script src="../'
        + LOCAL_SRC
        + '"></script><div class="highlight"><pre><code>flowchart LR\n A --&gt; B</code></pre></div>'
    )
    assert any("raw Mermaid source" in p for p in page_problems(raw))
    assert any("local mermaid.min.js" in p for p in page_problems(good.replace(LOCAL_SRC, "x.js")))
    assert any(
        "remote asset" in p
        for p in page_problems(good + '<script src="https://unpkg.com/mermaid@11/dist/mermaid.min.js"></script>')
    )
    assert any("CDN host" in p for p in page_problems(good + "<p>https://cdn.jsdelivr.net/npm/mermaid@11</p>"))
    assert any("nbconvert" in p for p in page_problems(good + '<div class="jp-Notebook"><div class="jp-Mermaid"></div></div>'))


@pytest.mark.skipif(
    importlib.util.find_spec("mkdocstrings") is None or importlib.util.find_spec("mkdocs_jupyter") is None,
    reason="needs the docs extra (pip install 'fraudkernel[docs]'); CI's docs job builds the site",
)
def test_built_site_renders_mermaid_from_the_local_script_only(tmp_path):
    cmd = [sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(tmp_path / "site")]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    site = tmp_path / "site"
    built_js = site / LOCAL_SRC
    assert built_js.is_file() and built_js.stat().st_size > 1_000_000
    assert (site / "assets/js/mermaid/LICENSE").is_file()

    expected = {p.stem: len(FENCE.findall(p.read_text())) for p in (ROOT / "docs").glob("*.md")}
    expected = {k: v for k, v in expected.items() if v}
    assert {"algogen", "scenarios", "evaluation", "concepts"} <= set(expected), expected
    for name, n in expected.items():
        page = (site / name / "index.html").read_text()
        assert len(PRE_MERMAID.findall(page)) == n, f"{name}: {n} mermaid fences in the source, built page differs"

    problems = {}
    for p in site.rglob("*.html"):
        if p.name == "404.html":
            continue
        found = page_problems(p.read_text())
        if found:
            problems[str(p.relative_to(site))] = found
    assert not problems, problems

    # Material only fetches Mermaid from the CDN when no global exists; if a Material upgrade drops that check, fail loudly.
    bundle = next((site / "assets" / "javascripts").glob("bundle.*.min.js")).read_text()
    assert 'typeof mermaid=="undefined"' in bundle, "Material no longer checks for an existing global mermaid"
