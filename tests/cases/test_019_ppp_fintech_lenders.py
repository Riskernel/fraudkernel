"""Episode 019: loan applications that share a disbursement bank account, found by a point-in-time fan-in feature.

The world is simulated (`ppp_fintech_lenders`, every parameter illustrative). The detector is one stock feature,
`counterparty_id_distinct_account_id` (distinct applicant accounts that named the same bank account in the trailing 30 days,
strictly before the event). The naive baseline checks each application alone (short form time and a large amount). Features come
from the observable view only; ground truth is read once, to score the test rows.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import fraudkernel
from fraudkernel.detectors.baselines import GradientBoosting, HandRules
from fraudkernel.eval.metrics import recall_at_budget
from fraudkernel.eval.splits import honest_split
from fraudkernel.features import build_features

N_EVENTS = 150_000
HORIZON_DAYS = 360  # labels arrive months late (config.DEFAULT_LABEL_SPECS), so the world needs room for them
BUDGET = 0.01
BANK_FAN_IN = "counterparty_id_distinct_account_id"


def naive_score(X) -> np.ndarray:
    """One application at a time: a rushed form and a big loan, no link to any other application."""
    return (X["session_sec"] < 60).to_numpy(float) + (X["amount"] >= 10_000).to_numpy(float) + 1e-6 * X["log_amount"].to_numpy()


def replay(seed: int) -> dict:
    t0 = time.perf_counter()
    obs = fraudkernel.make("ppp_fintech_lenders", seed=seed, n_events=N_EVENTS, horizon_days=HORIZON_DAYS, view="observable")
    truth = fraudkernel.make("ppp_fintech_lenders", seed=seed, n_events=N_EVENTS, horizon_days=HORIZON_DAYS)
    X = build_features(obs, include_raw=True)  # observable columns only
    sp = honest_split(obs.assign(is_fraud=truth["is_fraud"].to_numpy()))  # truth joins here, for scoring only
    Xte = X.iloc[sp.test_idx]
    y = sp.y_test
    gb = GradientBoosting(seed=0).fit(X.iloc[sp.train_idx], sp.y_train)
    out = {
        "test_fraud": int(y.sum()),
        "train_visible_positives": int(sp.y_train.sum()),
        "bank_fan_in": recall_at_budget(y, Xte[BANK_FAN_IN].fillna(0).to_numpy() + 1e-3 * Xte["log_amount"].to_numpy(), BUDGET),
        "naive_per_application": recall_at_budget(y, naive_score(Xte), BUDGET),
        "hand_rules": recall_at_budget(y, HandRules().score(Xte), BUDGET),
        "gradient_boosting": recall_at_budget(y, gb.score(Xte), BUDGET),
        "secs": time.perf_counter() - t0,
    }
    return out


SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def result() -> dict:
    """Mean over three seeds: a world holds only a few dozen operator batches, so one seed is noisy."""
    runs = [replay(seed=s) for s in SEEDS]
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    out["max_visible_share"] = max(r["train_visible_positives"] / r["test_fraud"] for r in runs)
    out["secs"] = sum(r["secs"] for r in runs)
    return out


def test_bank_fan_in_beats_per_application_check(result):
    assert result["bank_fan_in"] > 0.15  # run: 0.21 mean, 0.14 to 0.29 over seeds 0 to 2
    assert result["bank_fan_in"] > 5 * max(result["naive_per_application"], 0.01)  # run: naive 0.00


def test_bank_fan_in_beats_generic_hand_rules(result):
    """Hand rules fire on every busy device, so the honest agents (10 to 30 clients each) crowd out the real batches."""
    assert result["bank_fan_in"] > 5 * max(result["hand_rules"], 0.01)  # run: hand rules 0.01 or less


def test_labels_arrive_too_late_for_a_learner(result):
    """Few fraud labels are visible at the cutoff, so a fitted model has little to learn from; the feature needs no labels."""
    assert result["max_visible_share"] < 0.25  # run: 0.09 to 0.15
    assert result["bank_fan_in"] > 1.3 * result["gradient_boosting"]  # run: boosting 0.12 mean


def test_three_seeds_run_under_a_minute(result):
    assert result["secs"] < 60
