"""research/papers/pyproject.toml: the second distribution, one entry point per paper folder, same licence line as the core."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PAPERS = REPO / "research" / "papers"
TEXT = (PAPERS / "pyproject.toml").read_text(encoding="utf-8")
IDS = sorted(p.name for p in PAPERS.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def _section(name: str) -> str:
    m = re.search(rf"^\[{re.escape(name)}\]\n(.*?)(?=^\[|\Z)", TEXT, re.S | re.M)
    assert m, f"section [{name}] is missing"
    return m.group(1)


def _entry_points() -> dict[str, str]:
    body = _section('project.entry-points."fraudkernel.detectors"')
    return dict(re.findall(r'^([a-z][a-z0-9_]*)\s*=\s*"([^"]+)"\s*$', body, re.M))


def test_names_the_distribution_and_depends_on_the_core():
    project = _section("project")
    assert 'name = "fraudkernel-papers"' in project
    assert re.search(r'^dependencies = \["fraudkernel>=', project, re.M)
    extras = _section("project.optional-dependencies")
    assert "papers-torch = [" in extras and "papers-graph = [" in extras


def test_licence_lines_match_the_core():
    core = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    for line in ('license = { text = "Apache-2.0" }', '"License :: OSI Approved :: Apache Software License",'):
        assert line in core and line in TEXT


def test_entry_points_follow_the_naming_convention():
    eps = _entry_points()
    assert eps, "no entry points"
    assert {"dbdt", "ggbm", "catchm", "lebichot_cl", "tabformer", "apate"} <= set(eps)
    for pid, target in eps.items():
        assert target == f"fraudkernel_papers.{pid}.detector:Detector"


@pytest.mark.parametrize("pid", IDS)
def test_every_paper_folder_has_an_entry_point(pid):
    assert pid in _entry_points(), f'add {pid} = "fraudkernel_papers.{pid}.detector:Detector" to research/papers/pyproject.toml'


def test_wheel_keeps_the_template_tests_and_results_out():
    wheel = _section("tool.hatch.build.targets.wheel")
    for part in ("/_template", "/*/tests", "/*/results"):
        assert part in wheel
    assert 'sources]\n"" = "fraudkernel_papers"' in TEXT
