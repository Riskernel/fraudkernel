"""A detector that asks for a truth column is refused before any data is built; the CLI maps errors to fixed exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fraudkernel import cli
from fraudkernel.bench.runner import run_config
from fraudkernel.detectors import BaseDetector, LeakageError, register, unregister
from fraudkernel.schema import ExperimentConfig, Requirements

CONFIG = """
name: leaky
benchmark: fk-bench-v1
scenarios: [cnp_card_testing]
seeds: [0]
n_events: 5000
detector: {name: leaky_test_detector}
metrics: [recall_at_budget]
"""


class _Leaky(BaseDetector):
    name = "leaky_test_detector"
    requires = Requirements(columns=("is_fraud",))

    def fit(self, train):
        return self

    def score(self, batch):
        return np.zeros(len(batch.events))


@pytest.fixture
def leaky():
    register("leaky_test_detector")(_Leaky)
    try:
        yield
    finally:
        unregister("leaky_test_detector")


def test_run_config_raises_leakage_error(leaky, tmp_path: Path):
    p = tmp_path / "leaky.yaml"
    p.write_text(CONFIG)
    with pytest.raises(LeakageError, match="is_fraud"):
        run_config(ExperimentConfig.from_yaml(p))


def test_cli_exits_4_and_prints_the_error(leaky, tmp_path: Path, capsys):
    p = tmp_path / "leaky.yaml"
    p.write_text(CONFIG)
    code = cli.main(["bench", "run", str(p), "--out", str(tmp_path / "out.json")])
    assert code == 4
    assert "LeakageError" not in capsys.readouterr().out  # plain mode writes the message to stderr
    code = cli.main(["bench", "run", str(p), "--out", str(tmp_path / "out.json"), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 4 and out["error"] == "LeakageError" and "is_fraud" in out["message"] and out["exit_code"] == 4
    assert not (tmp_path / "out.json").exists()


def test_cli_exit_3_for_bad_config_and_2_for_missing_file(tmp_path: Path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG.replace("recall_at_budget", "no_such_metric").replace("leaky_test_detector", "gradient_boosting"))
    assert cli.main(["bench", "run", str(bad), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["error"] == "ValidationError"
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(CONFIG.replace("leaky_test_detector", "no_such_detector"))
    assert cli.main(["bench", "run", str(unknown), "--json"]) == 3
    assert "no_such_detector" in json.loads(capsys.readouterr().out)["message"]
    assert cli.main(["bench", "run", str(tmp_path / "missing.yaml")]) == 2


class _Boom(BaseDetector):
    name = "boom_test_detector"
    requires = Requirements(columns=())

    def fit(self, train):
        raise ValueError("fit blew up\nsecond line")

    def score(self, batch):
        return np.zeros(len(batch.events))


class _NeedsGraph(_Boom):
    """Graph views are built now, so the unsupported-requirement path is exercised by a detector that refuses in fit."""

    name = "graph_test_detector"
    requires = Requirements(columns=(), graph=True)

    def fit(self, train):
        raise NotImplementedError("graph views are not supported by this detector")


def _run_with(cls, tmp_path: Path, capsys, *extra: str):
    register(cls.name)(cls)
    try:
        p = tmp_path / "c.yaml"
        p.write_text(CONFIG.replace("leaky_test_detector", cls.name))
        code = cli.main(["bench", "run", str(p), "--out", str(tmp_path / "out.json"), *extra])
    finally:
        unregister(cls.name)
    return code, capsys.readouterr()


def test_detector_value_error_is_a_runtime_error_exit_1(tmp_path: Path, capsys):
    code, cap = _run_with(_Boom, tmp_path, capsys)
    assert code == 1
    assert cap.out == "" and "Traceback" not in cap.err
    assert len([ln for ln in cap.err.splitlines() if ln.strip()]) == 1 and "fit blew up second line" in cap.err
    code, cap = _run_with(_Boom, tmp_path, capsys, "--json")
    out = json.loads(cap.out)
    assert code == 1 and out["exit_code"] == 1 and out["error"] == "ValueError" and "fit blew up" in out["message"]
    assert not (tmp_path / "out.json").exists()


def test_unsupported_requirements_exit_3(tmp_path: Path, capsys):
    code, cap = _run_with(_NeedsGraph, tmp_path, capsys, "--json")
    out = json.loads(cap.out)
    assert code == 3 and out["error"] == "NotImplementedError" and "graph" in out["message"] and out["exit_code"] == 3
    code, cap = _run_with(_NeedsGraph, tmp_path, capsys)
    assert code == 3 and "unsupported" in cap.err and "Traceback" not in cap.err


def test_data_commands_are_wired_into_the_main_parser(capsys):
    assert cli.main(["data", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)
