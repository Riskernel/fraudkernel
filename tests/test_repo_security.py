"""Security and contributor files: pinned workflows, the scanners, the DCO check, templates, llms.txt and AGENTS.md."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT / (".git" + "hub")
WORKFLOWS = sorted((GH / "workflows").glob("*.yml"))
SHA_PIN = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def _steps(doc: dict):
    for job in doc["jobs"].values():
        yield from job.get("steps", [])


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_every_action_is_pinned_by_full_commit_sha(wf):
    doc = _load(wf)
    for job in doc["jobs"].values():
        assert "uses" not in job, f"{wf.name}: reusable workflows must be pinned too and are not used here"
    uses = [s["uses"] for s in _steps(doc) if "uses" in s]
    assert uses, wf.name
    for u in uses:
        assert SHA_PIN.match(u), f"{wf.name}: {u} is not pinned by a 40-character commit hash"
    # every pin keeps its human-readable version as a trailing comment
    for line in wf.read_text().splitlines():
        if "uses:" in line:
            assert re.search(r"@[0-9a-f]{40} # \S+", line), f"{wf.name}: add the version as a comment: {line.strip()}"


def test_dependabot_covers_actions_and_pip():
    doc = _load(GH / "dependabot.yml")
    assert doc["version"] == 2
    eco = {u["package-ecosystem"]: u for u in doc["updates"]}
    assert {"github-actions", "pip"} <= set(eco)
    assert all(u["schedule"]["interval"] == "weekly" and u["directory"] == "/" for u in eco.values())


def test_code_scanning_scorecard_and_audit_workflows():
    cq = _load(GH / "workflows" / "codeql.yml")
    assert set(cq["jobs"]["analyze"]["strategy"]["matrix"]["language"]) == {"python", "actions"}
    assert any(s.get("uses", "").startswith("github/codeql-action/analyze@") for s in _steps(cq))
    assert "schedule" in cq[True] and "pull_request" in cq[True]  # YAML reads the key "on" as True
    sc = _load(GH / "workflows" / "scorecard.yml")
    assert any(s.get("uses", "").startswith("ossf/scorecard-action@") for s in _steps(sc))
    assert any(s.get("uses", "").startswith("github/codeql-action/upload-sarif@") for s in _steps(sc))
    audit = (GH / "workflows" / "pip-audit.yml").read_text()
    assert re.search(r"pip install .*pip-audit==\d", audit), "pip-audit must be installed at an exact version"
    assert "pip-audit --skip-editable" in audit and "schedule:" in audit


def test_dco_workflow_runs_the_script_with_full_history():
    doc = _load(GH / "workflows" / "dco.yml")
    steps = list(_steps(doc))
    assert any(s.get("with", {}).get("fetch-depth") == 0 for s in steps)
    run = " ".join(s.get("run", "") for s in steps)
    assert "scripts/check_dco.sh" in run
    assert "${{" not in run, "untrusted pull-request values must reach the shell through env, not inline"


def _git(cwd, *args, **env):
    full = {
        **os.environ,
        "GIT_AUTHOR_NAME": "A Dev",
        "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "A Dev",
        "GIT_COMMITTER_EMAIL": "dev@example.com",
        **env,
    }
    return subprocess.run(["git", *args], cwd=cwd, env=full, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, name, msg, **env):
    (repo / name).write_text(name)
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", msg, **env)


def _run_dco(repo, base):
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "check_dco.sh"), base, "HEAD"], cwd=repo, capture_output=True, text=True
    )


def test_dco_script_accepts_signed_and_rejects_unsigned(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "base", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _commit(tmp_path, "one", "signed\n\nSigned-off-by: A Dev <dev@example.com>")
    ok = _run_dco(tmp_path, base)
    assert ok.returncode == 0 and "DCO: PASS (1 commits" in ok.stdout
    _commit(tmp_path, "two", "unsigned")
    bad = _run_dco(tmp_path, base)
    assert bad.returncode == 1 and "unsigned" in bad.stdout and "DCO: FAIL" in bad.stdout


def test_dco_script_checks_the_email_skips_bots_and_merges(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "base", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _commit(tmp_path, "wrong", "wrong email\n\nSigned-off-by: Someone <other@example.com>")
    assert _run_dco(tmp_path, base).returncode == 1
    _git(tmp_path, "reset", "-q", "--hard", base)
    _commit(
        tmp_path, "bot", "bump", GIT_AUTHOR_NAME="dependabot[bot]", GIT_AUTHOR_EMAIL="1+dependabot[bot]@users.noreply.github.com"
    )
    _commit(tmp_path, "upper", "ok\n\nSigned-off-by: A Dev <DEV@Example.com>")
    _git(tmp_path, "checkout", "-q", "-b", "side", base)
    _commit(tmp_path, "side", "side work\n\nSigned-off-by: A Dev <dev@example.com>")
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, "merge", "-q", "--no-ff", "side", "-m", "Merge side")
    ok = _run_dco(tmp_path, base)
    assert ok.returncode == 0, ok.stdout
    assert subprocess.run(["bash", str(ROOT / "scripts" / "check_dco.sh")], capture_output=True).returncode == 2


def test_contributing_documents_the_sign_off():
    text = (ROOT / "CONTRIBUTING.md").read_text()
    assert "Developer Certificate of Origin" in text and "git commit -s" in text and "scripts/check_dco.sh" in text


def test_pull_request_template_checklist():
    text = (GH / "pull_request_template.md").read_text().lower()
    for key in ("signed off", "leak-free", "dataset licence", "copied-code licence", "pytest", "ruff", "pyright"):
        assert key in text, key
    assert text.count("- [ ]") >= 7


def test_new_issue_forms_have_a_required_field_and_unique_ids():
    for name in ("detector_request.yml", "dataset_request.yml"):
        doc = _load(GH / "ISSUE_TEMPLATE" / name)
        assert doc["name"] and doc["description"] and doc["labels"]
        ids = [b["id"] for b in doc["body"]]
        assert len(ids) == len(set(ids))
        assert any(b.get("validations", {}).get("required") for b in doc["body"])


def test_security_policy_names_the_scanners():
    text = (ROOT / "SECURITY.md").read_text()
    for key in ("CodeQL", "Scorecard", "pip-audit", "Dependabot", "commit hash", "Developer Certificate of Origin"):
        assert key in text, key


def test_llms_txt_follows_the_format_and_every_link_resolves():
    lines = (ROOT / "llms.txt").read_text().splitlines()
    assert lines[0] == "# fraudkernel" and lines[2].startswith("> ")
    assert "riskernel.com/?r=gh-fraudkernel" in lines[2]
    links = re.findall(r"\]\((https://[^)]+)\)", "\n".join(lines))
    assert len(links) >= 10
    for url in links:
        if url.startswith("https://github.com/Riskernel/fraudkernel/blob/main/"):
            assert (ROOT / url.split("/blob/main/")[1]).is_file(), url
        else:
            page = url.removeprefix("https://riskernel.github.io/fraudkernel/").strip("/")
            assert url.startswith("https://riskernel.github.io/fraudkernel/") and (ROOT / "docs" / f"{page}.md").is_file(), url


def test_agents_md_names_the_real_gates_and_commands():
    text = (ROOT / "AGENTS.md").read_text()
    gate = (ROOT / "scripts" / "gate.sh").read_text()
    assert "scripts/gate.sh" in text
    for cmd in ("ruff check", "ruff format --check", "pyright", "pytest", "mkdocs build --strict", "gitleaks"):
        assert cmd in text and cmd.split()[0] in gate, cmd
    for sub in re.findall(r"^fraudkernel (\w+)", text, re.M):
        assert sub in {"simulate", "audit", "schema", "detectors", "bench"}, sub
    assert (ROOT / "experiments" / "smoke.yaml").is_file() and "experiments/smoke.yaml" in text
