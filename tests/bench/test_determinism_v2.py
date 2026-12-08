"""The smoke config twice gives identical deterministic JSON; the v2 extras, null reason codes, workers and explain paths."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fraudkernel import cli
from fraudkernel.bench import v2
from fraudkernel.bench.runner import run_config
from fraudkernel.detectors import BaseDetector, register, unregister
from fraudkernel.schema import V2_METRICS, ExperimentConfig, Requirements

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def smoke() -> ExperimentConfig:
    return ExperimentConfig.from_yaml(ROOT / "experiments" / "smoke.yaml")


def test_smoke_twice_is_byte_identical(smoke):
    a, b = run_config(smoke), run_config(smoke)
    assert a.deterministic_json() == b.deterministic_json()
    assert "timing" not in json.loads(a.deterministic_json()) and "timing" in json.loads(a.to_json())


def test_smoke_has_v2_metrics_and_null_reason_codes(smoke):
    rec = run_config(smoke)
    (row,) = rec.rows
    assert set(row.metrics) == {m for m in V2_METRICS if not m.startswith("score_")}
    for m in ("reason_code_coverage", "reason_code_stability"):
        assert row.metrics[m].estimate is None and row.metrics[m].lo is None  # never a filled number
    assert row.metrics["recall_at_fpr_0.01"].estimate is not None
    lo_fpr = row.metrics["recall_at_fpr_0.001"].estimate
    assert lo_fpr is not None and row.metrics["recall_at_fpr_0.01"].estimate >= lo_fpr
    (t,) = rec.timing
    assert t.score_median_us and t.score_p99_us and t.score_p99_us >= t.score_median_us and t.fit_seconds
    assert rec.dataset.full_spec is False and rec.code.fraudkernel_version


def test_workers_do_not_change_the_result(smoke):
    kw = {"scenarios": ["cnp_card_testing"], "seeds": [0, 1], "n_events": 8000}
    assert run_config(smoke, workers=1, **kw).deterministic_json() == run_config(smoke, workers=2, **kw).deterministic_json()


class _Amount(BaseDetector):
    name = "amount_explainer_test"
    requires = Requirements(features=False, labels=False)

    def fit(self, train):
        return self

    def score(self, batch):
        return batch.events["amount"].to_numpy("float64")

    def explain(self, batch, top_k=3):
        return [["amount"] for _ in range(len(batch.events))]


def test_detector_with_explain_gets_coverage_and_stability(smoke):
    register("amount_explainer_test")(_Amount)
    try:
        cfg = ExperimentConfig.model_validate({**smoke.model_dump(), "detector": {"name": "amount_explainer_test"}})
        (row,) = run_config(cfg).rows
    finally:
        unregister("amount_explainer_test")
    assert row.metrics["reason_code_coverage"].estimate == 1.0
    assert row.metrics["reason_code_stability"].estimate == 1.0


def test_window_ids_cut_equal_time_slices():
    import pandas as pd

    w = v2.window_ids(pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])))
    assert w.tolist() == [0, 1, 2, 3, 3] and v2.spec()["version"] == "fk-bench-v2"


def test_cli_bench_run_json_end_to_end(tmp_path: Path, capsys):
    out = tmp_path / "r.json"
    assert cli.main(["bench", "run", str(ROOT / "experiments" / "smoke.yaml"), "--json", "--out", str(out)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["out"] == str(out) and doc["result"]["config_name"] == "smoke"
    assert json.loads(out.read_text())["rows"][0]["scenario"] == "cnp_card_testing"
    assert np.isfinite(doc["result"]["summary"]["cnp_card_testing"]["pr_auc"]["mean"])
