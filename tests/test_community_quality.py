"""Guards for the community files and the CI workflows (structure, least privilege, brand rules)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT / (".git" + "hub")
WORKFLOWS = sorted((GH / "workflows").glob("*.yml"))


# The only jobs allowed to hold a write grant, and exactly what they may hold.
WRITE_GRANTS = {
    # trusted publishing: the only grant is the OIDC token, no repository write access
    ("release.yml", "publish"): {"id-token": "write"},
    # code scanning uploads its results to the Security tab
    ("codeql.yml", "analyze"): {"contents": "read", "security-events": "write"},
    # scorecard uploads results and signs them with the OIDC token
    ("scorecard.yml", "analysis"): {"contents": "read", "actions": "read", "security-events": "write", "id-token": "write"},
}


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def test_every_workflow_declares_least_privilege_permissions():
    assert len(WORKFLOWS) >= 4
    for wf in WORKFLOWS:
        doc = _load(wf)
        assert doc.get("permissions") == {"contents": "read"}, f"{wf.name}: top-level permissions must be contents: read"
        for name, job in doc["jobs"].items():
            perms = job.get("permissions", doc["permissions"])
            if (wf.name, name) in WRITE_GRANTS:
                assert perms == WRITE_GRANTS[(wf.name, name)], f"{wf.name}:{name} may grant only {WRITE_GRANTS[(wf.name, name)]}"
                continue
            assert all(v in ("read", "none") for v in perms.values()), f"{wf.name}:{name} grants write access"


def test_tests_workflow_matrix_and_jobs():
    doc = _load(GH / "workflows" / "tests.yml")
    versions = [str(v) for v in doc["jobs"]["pytest"]["strategy"]["matrix"]["python-version"]]
    assert versions == ["3.10", "3.11", "3.12", "3.13"]
    assert {"pytest", "typecheck", "wheel", "docs"} <= set(doc["jobs"])
    text = (GH / "workflows" / "tests.yml").read_text()
    assert "--cov-fail-under=90" in text
    assert "scripts/wheel_smoke.sh" in text
    assert "pyright src" in text


def test_gitleaks_scans_full_history():
    doc = _load(GH / "workflows" / "gitleaks.yml")
    steps = doc["jobs"]["scan"]["steps"]
    assert any(s.get("with", {}).get("fetch-depth") == 0 for s in steps)


def test_issue_forms_are_valid():
    forms = sorted((GH / "ISSUE_TEMPLATE").glob("*.yml"))
    names = {f.name for f in forms}
    assert {"bug.yml", "scenario_request.yml", "case_request.yml", "config.yml"} <= names
    for f in forms:
        doc = _load(f)
        if f.name == "config.yml":
            assert doc["blank_issues_enabled"] is False
            continue
        assert doc["name"] and doc["description"] and doc["labels"]
        ids = [b["id"] for b in doc["body"] if "id" in b]
        assert len(ids) == len(set(ids)), f"{f.name}: duplicate field ids"
        assert any(b.get("validations", {}).get("required") for b in doc["body"]), f"{f.name}: no required field"


def test_codeowners_security_changelog_exist():
    assert re.search(r"^\*\s+@\S+", (GH / "CODEOWNERS").read_text(), re.M)
    sec = (ROOT / "SECURITY.md").read_text()
    assert "Reporting a vulnerability" in sec and "fraudkernel audit" in sec
    log = (ROOT / "CHANGELOG.md").read_text()
    assert "## [Unreleased]" in log and "## [0.1.0]" in log


def test_help_wanted_drafts_are_four_and_complete():
    text = (ROOT / "docs" / "help_wanted_issues.md").read_text()
    sections = re.split(r"^## ", text, flags=re.M)[1:]
    assert len(sections) == 4
    for s in sections:
        for key in ("**Why.**", "**What.**", "**Done when.**"):
            assert key in s, f"missing {key} in {s.splitlines()[0]}"


def test_community_copy_obeys_brand_rules():
    files = [
        ROOT / "SECURITY.md",
        ROOT / "CHANGELOG.md",
        ROOT / "docs" / "help_wanted_issues.md",
        *GH.rglob("*.yml"),
        *GH.rglob("*.md"),
        GH / "CODEOWNERS",
    ]
    for f in files:
        t = f.read_text()
        assert not re.search(r"pat[e]nt", t, re.I), f"{f.name} breaks a brand rule"
        assert not re.search(r"riskernel\s*(?:\u2122|\u00ae|&trade;|&reg;)", t, re.I), f"{f.name}: mark sign on Riskernel"


def test_release_workflow_uses_oidc_trusted_publishing():
    text = (GH / "workflows" / "release.yml").read_text()
    doc = _load(GH / "workflows" / "release.yml")
    assert doc["jobs"]["publish"]["environment"] == "pypi"
    assert re.search(r"pypa/gh-action-pypi-publish@[0-9a-f]{40} # release/v1", text)  # pinned by commit
    assert "password" not in text and "secrets." not in text
