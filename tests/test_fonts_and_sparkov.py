"""Guards: self-hosted IBM Plex (no Google Fonts call anywhere), and the Sparkov proof cited only through its JSON."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from fraudkernel.audit import audit_file

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "docs" / "assets" / "fonts"
SCAN = ["src", "docs", "mkdocs.yml", "scripts"]


def _text_files():
    for name in SCAN:
        base = ROOT / name
        files = [base] if base.is_file() else base.rglob("*")
        for f in files:
            if f.is_file() and f.suffix in {".py", ".css", ".html", ".md", ".yml", ".txt", ".js"}:
                yield f


def test_no_google_fonts_reference_anywhere():
    # Built from pieces so this file does not match its own scan.
    needles = ["fonts." + "googleapis", "fonts." + "gstatic"]
    hits = [str(f) for f in _text_files() if f != Path(__file__) and any(n in f.read_text(errors="ignore") for n in needles)]
    assert hits == []


def test_docs_fonts_are_woff2_with_licence():
    woff = sorted(p.name for p in FONT_DIR.glob("*.woff2"))
    assert len(woff) == 6 and all(n.startswith("IBMPlex") for n in woff)
    for p in FONT_DIR.glob("*.woff2"):
        assert p.read_bytes()[:4] == b"wOF2"
    assert "SIL Open Font License" in (FONT_DIR / "LICENSE-IBM-Plex-Sans").read_text()
    assert "SIL Open Font License" in (FONT_DIR / "LICENSE-IBM-Plex-Mono").read_text()


def test_fonts_css_points_only_at_local_files():
    css = (ROOT / "docs" / "stylesheets" / "fonts.css").read_text()
    urls = re.findall(r'url\("([^"]+)"\)', css)
    assert len(urls) == 6
    for u in urls:
        assert u.startswith("../assets/fonts/") and (ROOT / "docs" / "stylesheets" / u).resolve().exists()
    assert "fonts.css" in (ROOT / "docs" / "stylesheets" / "extra.css").read_text()


def test_audit_report_embeds_plex_and_makes_no_network_reference(tmp_path):
    n = 600
    df = pd.DataFrame(
        {
            "event_time": pd.date_range("2025-01-01", periods=n, freq="h"),
            "score": [(i % 50) / 50 for i in range(n)],
            "is_fraud": [1 if i % 50 > 46 else 0 for i in range(n)],
        }
    )
    src = tmp_path / "s.parquet"
    df.to_parquet(src, index=False)
    out = tmp_path / "r.html"
    audit_file(src, out)
    html = out.read_text()
    assert html.count("@font-face") == 4
    assert html.count("data:font/woff2;base64,") == 4
    assert not re.search(r"(?:src|href)=[\"']https?://(?!riskernel\.com)", html)
    assert "@import" not in html and "googleapis" not in html


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_sparkov_block_in_docs_is_rendered_from_the_json():
    assert subprocess.run([sys.executable, str(ROOT / "scripts" / "render_readme.py"), "--check"]).returncode == 0
    res = json.loads((ROOT / "results" / "sparkov" / "sparkov_audit.json").read_text())
    block = _load("render_readme").render_sparkov(res)
    assert f"{res['summary']['rows']:,}" in block and f"{res['summary']['fraud']:,}" in block


def test_sparkov_block_fails_closed_on_missing_field():
    with pytest.raises(KeyError):
        _load("render_readme").render_sparkov({"summary": {}})


def test_no_sparkov_source_or_scored_copy_is_tracked():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.lower()
    assert "fraudtest" not in files and "fraudtrain" not in files and "sparkov_scored" not in files
