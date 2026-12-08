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


def _per_seed(seeds=(0, 1, 2, 3)):
    cols = [
        "scenario", "baseline", "protocol", "seed", "n_test", "test_fraud", "test_cases", "auc", "pr_auc",
        "recall_at_budget", "dollar_recall", "case_recall", "time_to_first_alert_h", "fp_per_tp",
    ]  # fmt: skip
    rows = []
    for sc in ("app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"):
        for proto, base in (
            ("honest_time", 0.4),
            ("honest_exclude", 0.4),
            ("matured_labels", 0.6),
            ("oracle", 0.8),
            ("naive_random", 0.7),
        ):
            for i, sd in enumerate(seeds):
                rows.append(
                    [sc, "gradient_boosting", proto, sd, 1000, 5 + i, 3, 0.9, 0.5, base + 0.01 * i, 0.5, 0.9, 1.0, float("inf")]
                )
                rows.append([sc, "hand_rules", proto, sd, 1000, 5, 3, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 9.0])  # never in the headline
    df = pd.DataFrame(rows, columns=cols)
    for i, c in enumerate(("case_within_1h", "case_within_24h", "case_before_exit")):
        df[c] = 0.3 + 0.1 * i + 0.01 * df["seed"]
    return df


def test_headline_has_spread_and_paired_gaps(mr):
    h = mr.headline(_per_seed(), 0.01)
    row = h["cnp_card_testing"]
    d = row["recall_honest"]
    assert d["mean"] == pytest.approx(0.415) and d["n_seeds"] == 4 and len(d["per_seed"]) == 4
    assert d["sd"] == pytest.approx(np.std([0.4, 0.41, 0.42, 0.43], ddof=1), abs=1e-6)
    assert d["lo"] < d["mean"] < d["hi"]
    g = row["gaps"]["label_delay"]  # matured minus honest = 0.2 in every seed, sd 0
    assert g["mean"] == pytest.approx(0.2) and g["crosses_zero"] is False
    assert row["gaps"]["immature_exclusion"]["crosses_zero"] is True  # identical numbers: the difference is exactly 0
    assert row["max_recall"]["mean"] == pytest.approx(np.mean([1.0, 1.0, 1.0, 1.0]))
    assert row["fp_per_tp_honest"]["mean"] is None if "fp_per_tp_honest" in row else True
    json.dumps(h, allow_nan=False)


def test_clean_handles_nan_inf_and_numpy(mr):
    assert mr._clean(float("nan")) is None and mr._clean(math.inf) is None
    assert mr._clean(np.float64(0.12345678)) == 0.123457
    assert isinstance(mr._clean(np.int64(3)), int) and mr._clean("x") == "x"


def test_seed_mean_table_averages_each_seed(st):
    per_seed, mean = st.build_table_seeds(["cnp_card_testing"], (0, 1), 6000)
    assert set(per_seed.seed) == {0, 1}
    # the ablation rows live in per_seed only (the score table lists the shipped models)
    assert len(mean) == len(per_seed[per_seed.baseline != st.ABLATION_BASELINE]) // 2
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
