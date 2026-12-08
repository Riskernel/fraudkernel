"""Shared helpers for the episode case tests: score a world with the registered detectors at the benchmark budget."""

from __future__ import annotations

import numpy as np

import fraudkernel
from fraudkernel.baselines import GradientBoosting
from fraudkernel.detectors.baselines import HandRules
from fraudkernel.eval import alert_mask, honest_split
from fraudkernel.features import build_features

N_EVENTS = 150_000
BUDGET = 0.01


def score_world(scenario: str, seed: int = 0, n_events: int = N_EVENTS, use_labels: bool = True):
    """Return (test frame, scores by detector). Train on the first 60% of time, score the rest."""
    df = fraudkernel.make(scenario, seed=seed, n_events=n_events)
    X = build_features(df, use_labels=use_labels)
    sp = honest_split(df, train_frac=0.6)
    gb = GradientBoosting()
    gb.fit(X.iloc[sp.train_idx], sp.y_train)
    Xt = X.iloc[sp.test_idx]
    test = df.iloc[sp.test_idx].copy()
    scores = {
        "gradient_boosting": np.asarray(gb.score(Xt), float),
        "hand_rules": np.asarray(HandRules().score(Xt), float),
        "amount_only": test["amount"].to_numpy(float),
    }
    return df, X, test, scores


def recall(test, score, mask=None, budget: float = BUDGET) -> float:
    """Share of the masked fraud events that sit inside the top `budget` share of all test scores."""
    alert = alert_mask(np.asarray(score, float), budget=budget)
    sel = (test["is_fraud"].to_numpy() == 1) if mask is None else np.asarray(mask)
    return float(alert[sel].mean())
