"""Every link in the repo names its GitHub home, Riskernel/fraudkernel; the old personal-account home must not come back.

The repo moved from Amir's personal account to the Riskernel organization on 2026-11-12. GitHub redirects the old URL,
so a stale link still works and nobody notices it; this test does.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_OWNER = "ash" + "achar"  # split so this file does not match its own check
STALE = (f"{OLD_OWNER}/", f"github.com/{OLD_OWNER}", f"{OLD_OWNER}.github.io")


def _tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode().split("\0") if p]


def test_no_tracked_file_points_at_the_old_github_home():
    hits = []
    for path in _tracked_files():
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if any(s in line for s in STALE):
                hits.append(f"{path.relative_to(ROOT)}:{n}")
    assert not hits, f"old GitHub home still named (use Riskernel/fraudkernel): {hits[:20]}"


def test_project_metadata_names_the_new_home():
    mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "repo_url: https://github.com/Riskernel/fraudkernel" in mkdocs
    assert "repo_name: Riskernel/fraudkernel" in mkdocs
    assert 'repository-code: "https://github.com/Riskernel/fraudkernel"' in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
