"""The config runner reproduces the v1 reference numbers exactly (same code path, same seeds)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from fraudkernel import bench
from fraudkernel.bench.runner import run_config
from fraudkernel.schema import V1_METRICS, ExperimentConfig

ROOT = Path(__file__).resolve().parents[2]


def _reference():
    spec = importlib.util.spec_from_file_location("bench_reference", ROOT / "scripts" / "bench_reference.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_reference"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_gb_pit_config_equals_bench_reference_exactly():
    cfg = ExperimentConfig.from_yaml(ROOT / "experiments" / "gb_pit.yaml")
    small = ExperimentConfig.model_validate({**cfg.model_dump(), "ci": {"n_boot": 20}})  # estimates do not depend on n_boot
    rec = run_config(small, scenarios=["cnp_card_testing"], seeds=[0], n_events=100_000)
    task = bench.load("cnp_card_testing", 0, n_events=100_000)
    Xtr, Xte = task.features(include_raw=True)
    ref = _reference()._model_row("gb_pit", task, "cnp_card_testing", 0, 100_000, Xtr, Xte)
    (row,) = rec.rows
    for m in V1_METRICS:
        assert row.metrics[m].estimate == ref[m], m
    assert row.test_fraud == ref["test_fraud"] and row.test_cases == ref["test_cases"]
    assert rec.dataset.full_spec is False  # a shrunken run says so
    assert rec.benchmark == "fk-bench-v2" and set(V1_METRICS) <= set(rec.summary["cnp_card_testing"])
