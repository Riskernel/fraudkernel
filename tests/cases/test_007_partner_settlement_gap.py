"""Episode 007: partner volume that is booked but never settled in cash, found by a point-in-time reconciliation feature.

The world is simulated (`partner_settlement_gap`, every parameter illustrative). The detector is `reconcile_features`:
for each booking, the volume booked for the partner in the trailing 30 days that is at least 5 days old, minus the cash
deposited for the partner in those 30 days, strictly before the event. The naive baseline looks at each booking alone (its
size). Features come from the observable view only; ground truth is read once, to score the test rows.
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
from fraudkernel.features.reconcile import reconcile_features

N_EVENTS = 120_000
HORIZON_DAYS = 360  # labels arrive months late (config.DEFAULT_LABEL_SPECS), so the world needs room for them
BUDGET = 0.01
SEEDS = (0, 1, 2)


def reconcile_score(obs) -> np.ndarray:
    """Share of due volume with no matching cash, with the dollar gap as a tie-break."""
    R = reconcile_features(obs)
    return (R["settle_gap_ratio"].fillna(0) + 1e-3 * np.log1p(R["settle_gap_usd"].fillna(0).clip(lower=0))).to_numpy()


def amount_rule_score(obs) -> np.ndarray:
    """One booking at a time: its size. Deposits and other events score zero."""
    return np.where(obs["event_type"].to_numpy() == "payment", obs["amount"].to_numpy(), 0.0)


def replay(seed: int) -> dict:
    t0 = time.perf_counter()
    obs = fraudkernel.make("partner_settlement_gap", seed=seed, n_events=N_EVENTS, horizon_days=HORIZON_DAYS, view="observable")
    truth = fraudkernel.make("partner_settlement_gap", seed=seed, n_events=N_EVENTS, horizon_days=HORIZON_DAYS)
    X = build_features(obs, include_raw=True)  # observable columns only
    sp = honest_split(obs.assign(is_fraud=truth["is_fraud"].to_numpy()))  # truth joins here, for scoring only
    te, y = sp.test_idx, sp.y_test
    gb = GradientBoosting(seed=0).fit(X.iloc[sp.train_idx], sp.y_train)
    return {
        "test_fraud": int(y.sum()),
        "train_visible_positives": int(sp.y_train.sum()),
        "reconcile": recall_at_budget(y, reconcile_score(obs)[te], BUDGET),
        "amount_rule": recall_at_budget(y, amount_rule_score(obs)[te], BUDGET),
        "hand_rules": recall_at_budget(y, HandRules().score(X.iloc[te]), BUDGET),
        "gradient_boosting": recall_at_budget(y, gb.score(X.iloc[te]), BUDGET),
        "secs": time.perf_counter() - t0,
    }


@pytest.fixture(scope="module")
def result() -> dict:
    runs = [replay(seed=s) for s in SEEDS]
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    out["min_reconcile"] = min(r["reconcile"] for r in runs)
    out["max_visible_share"] = max(r["train_visible_positives"] / r["test_fraud"] for r in runs)
    out["secs"] = sum(r["secs"] for r in runs)
    return out


def test_reconciliation_beats_the_amount_rule(result):
    assert result["min_reconcile"] > 0.85  # run: 0.96 mean, 0.957 to 0.958 over seeds 0 to 2
    assert result["reconcile"] > 10 * max(result["amount_rule"], 0.01)  # run: amount rule 0.02 mean


def test_reconciliation_beats_generic_hand_rules(result):
    """The phantom partners look like honest ones by size, rate and identity; hand rules have nothing to fire on."""
    assert result["reconcile"] > 10 * max(result["hand_rules"], 0.01)  # run: hand rules 0.05 mean


def test_recall_is_partial_not_perfect(result):
    """On seed 0 the review budget caps recall below 1 (480 reviews for 501 phantom bookings), and a small share of
    phantom bookings sit inside the grace window, where nothing is due yet and they cannot score."""
    assert result["reconcile"] < 1.0  # run: 0.96


def test_labels_arrive_too_late_for_a_learner(result):
    """Few fraud labels are visible at the cutoff, so a fitted model has little to learn from; the feature needs no labels."""
    assert result["max_visible_share"] < 0.25  # run: 0.01 to 0.10
    assert result["reconcile"] > 5 * max(result["gradient_boosting"], 0.01)  # run: boosting 0.02 mean


def test_three_seeds_run_under_a_minute(result):
    assert result["secs"] < 60  # run: about 15 s
