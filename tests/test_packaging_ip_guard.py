"""Packaging & PyPI release guard: built wheel and sdist carry metadata and ship required package files cleanly."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = pytest.importorskip("tomli")

import fraudkernel

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_metadata_and_version_match():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = cfg["project"]
    assert proj["version"] == fraudkernel.__version__ == "0.3.0"
    assert proj["readme"] == "README.md"
    urls = proj["urls"]
    assert {"Homepage", "Repository", "Documentation", "Issues", "Changelog", "Riskernel"} <= set(urls)
    wheel_cfg = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel_cfg["packages"] == ["src/fraudkernel"]


@pytest.mark.skipif(
    importlib.util.find_spec("build") is None or importlib.util.find_spec("hatchling") is None,
    reason="needs build and hatchling installed",
)
def test_built_wheel_and_sdist_ship_clean_package(tmp_path: Path):
    dist = tmp_path / "dist"
    res = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    assert len(wheels) == 1 and len(sdists) == 1

    with zipfile.ZipFile(wheels[0]) as zf:
        whl_names = zf.namelist()
    assert "fraudkernel/py.typed" in whl_names
    assert "fraudkernel/schema/agent_bridge.py" in whl_names
    assert "fraudkernel/serve/bridge.py" in whl_names
    assert "fraudkernel/policy/demo/policy.yaml" in whl_names

    with tarfile.open(sdists[0], "r:gz") as tf:
        sdist_names = tf.getnames()
    assert any(n.endswith("/README.md") for n in sdist_names)
    assert any(n.endswith("/LICENSE") for n in sdist_names)
    assert any(n.endswith("/NOTICE") for n in sdist_names)
    assert not [n for n in sdist_names if n.endswith("/.env")]
