"""Unit tests for scripts/make_results.py and the seed-mean score table (small, fast, real simulator)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mr():
    return _load("make_results")


@pytest.fixture(scope="module")
def st():
    return _load("score_table")


def _per_seed(rows):
    cols = [
        "scenario", "baseline", "protocol", "seed", "n_test", "test_fraud",
        "auc", "recall_at_budget", "dollar_recall", "fp_per_tp",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def test_headline_is_the_mean_over_seeds_with_ceiling(mr):
    rows = []
    for sc in mr.HEADLINE_SCENARIOS:
        for proto in ("honest_time", "naive_random"):
            rows.append([sc, "gradient_boosting", proto, 0, 1000, 5, 0.9, 0.6, 0.5, 2.0])
            rows.append([sc, "gradient_boosting", proto, 1, 1000, 20, 0.7, 0.2, 0.3, float("inf")])
            rows.append([sc, "hand_rules", proto, 0, 1000, 5, 0.1, 0.1, 0.1, 9.0])  # other baselines never enter the headline
    h = mr.headline(_per_seed(rows), 0.01)
    row = h["cnp_card_testing"]
    assert row["auc_honest"] == pytest.approx(0.8)
    assert row["recall_honest"] == pytest.approx(0.4)
    # ceiling per seed: min(1, ceil(10)/5)=1 and min(1, 10/20)=0.5; mean 0.75
    assert row["max_recall_honest"] == pytest.approx(0.75)
    assert row["test_prevalence_honest"] == pytest.approx((0.005 + 0.02) / 2)
    assert row["fp_per_tp_honest"] is None  # inf never reaches the JSON
    json.dumps(h, allow_nan=False)


def test_clean_handles_nan_inf_and_numpy(mr):
    assert mr._clean(float("nan")) is None and mr._clean(math.inf) is None
    assert mr._clean(np.float64(0.12345678)) == 0.123457
    assert isinstance(mr._clean(np.int64(3)), int) and mr._clean("x") == "x"


def test_seed_mean_table_averages_each_seed(st):
    per_seed, mean = st.build_table_seeds(["cnp_card_testing"], (0, 1), 6000)
    assert set(per_seed.seed) == {0, 1}
    assert len(mean) == len(per_seed) // 2
    gb = "gradient_boosting"
    for proto in ("honest_time", "naive_random"):
        a = per_seed[(per_seed.baseline == gb) & (per_seed.protocol == proto)].auc.mean()
        assert mean[(mean.baseline == gb) & (mean.protocol == proto)].auc.iloc[0] == pytest.approx(a)
    # the mean is not just seed 0: the two seeds differ, which is exactly what the old table hid
    s0 = per_seed[(per_seed.seed == 0) & (per_seed.baseline == gb) & (per_seed.protocol == "honest_time")].auc.iloc[0]
    assert abs(mean[(mean.baseline == gb) & (mean.protocol == "honest_time")].auc.iloc[0] - s0) > 1e-6


def test_seed_label(st):
    assert st.seed_label(0) == "seed 0"
    assert st.seed_label([0, 1, 2]) == "mean of seeds 0, 1, 2"
