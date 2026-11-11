"""The result files notebook 01 reads ship inside the wheel, byte-identical to results/ (Colab has no checkout)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraudkernel import _results

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", _results.NAMES)
def test_packaged_copy_is_byte_identical_to_results(name):
    src = ROOT / "results" / name
    if not src.exists():
        pytest.skip(f"results/{name} not generated yet")
    assert _results.read_text(name).encode("utf-8") == src.read_bytes(), "run python scripts/sync_packaged_results.py"


def test_load_prefers_the_local_file_and_falls_back_to_the_package(tmp_path):
    local = tmp_path / "results.json"
    local.write_text('{"local": true}')
    assert _results.load("results.json", local) == {"local": True}
    assert "headline" in _results.load("results.json", tmp_path / "missing.json")


def test_unknown_name_is_refused():
    with pytest.raises(FileNotFoundError):
        _results.read_text("../pyproject.toml")


def test_wheel_config_ships_the_whole_package_directory():
    text = (ROOT / "pyproject.toml").read_text()
    assert '[tool.hatch.build.targets.wheel]\npackages = ["src/fraudkernel"]' in text
