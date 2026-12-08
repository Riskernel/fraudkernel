"""Episode 006: a compromised payment terminal sends dozens of wire orders in about four hours.

The simulated replay is the `wire_order_burst` typology of the `wire_bursts` scenario: a wire hub account that normally sends
about 1.5 orders per working day sends 30 to 40 within about four hours on a Thursday afternoon, to one-off beneficiaries (every
figure illustrative; the public record is context for the shape only, and the real reject-and-resend step is not modelled).
Two named detectors, both on the point-in-time feature table built from the observable columns only:

* a velocity rule with no training: the account's 7-day amount times its count of distinct beneficiaries;
* the registered `gradient_boosting` baseline, fitted on the first 60% of time.

The naive baseline is a bare amount ranking; the registered `hand_rules` engine is shown beside it and is NOT better than
amount on event recall, which the test states. The truth columns (`typology`, `case_id`) only score the result. Thresholds
come from runs on seeds 0 to 2, with margin; no simulator setting was tuned to pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.baselines import GradientBoosting
from fraudkernel.bench import SPEC
from fraudkernel.detectors.baselines import HandRules
from fraudkernel.eval import alert_mask, honest_split
from fraudkernel.eval.metrics import recall_at_budget
from fraudkernel.features.pit import build_features

N = 150_000
BUDGET = float(SPEC["budget"])  # the benchmark alert budget, imported rather than restated
TYPOLOGY = "wire_order_burst"


def velocity_rule(feats: pd.DataFrame) -> np.ndarray:
    """7-day amount sent by the account times the number of distinct beneficiaries it has paid (observable features)."""
    return np.nan_to_num((feats.account_id_amt_7d * feats.account_id_distinct_counterparty_id).to_numpy(dtype=float))


def after_first_alert(test: pd.DataFrame, whole: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Share of a case's orders placed strictly after its first alert, and median minutes from first order to first alert."""
    alerted = alert_mask(np.asarray(score, float), budget=BUDGET)
    d = test[whole].assign(a=alerted[whole]).sort_values("event_time")
    first = d[d.a].groupby("case_id").event_time.min()
    after = d.event_time.gt(d.case_id.map(first)) & d.case_id.isin(first.index)
    start = d.groupby("case_id").event_time.min().reindex(first.index)
    return float(after.mean()), float(((first - start).dt.total_seconds() / 60).median())


@pytest.fixture(scope="module", params=[0, 1, 2])
def replay(request):
    df = fraudkernel.make("wire_bursts", seed=request.param, n_events=N)
    obs = fraudkernel.make("wire_bursts", seed=request.param, n_events=N, view="observable")  # no truth columns
    assert obs.index.equals(df.index)
    split = honest_split(df, train_frac=0.6)
    raw = build_features(obs, include_raw=True)
    feats = build_features(obs)
    model = GradientBoosting()
    model.fit(feats.iloc[split.train_idx], split.y_train)
    test = df.iloc[split.test_idx]
    train_cases = set(df.iloc[split.train_idx].case_id.dropna())
    return {
        "df": df,
        "obs": obs,
        "test": test,
        "y": (test.typology == TYPOLOGY).to_numpy(),
        "whole": ((test.typology == TYPOLOGY) & ~test.case_id.isin(train_cases)).to_numpy(),
        "amount": obs.amount.to_numpy()[split.test_idx],
        "rule": velocity_rule(feats.iloc[split.test_idx]),
        "gb": model.score(feats.iloc[split.test_idx]),
        "hand_rules": HandRules().fit(raw).score(raw)[split.test_idx],
    }


def test_world_has_the_pattern(replay):
    df = replay["df"]
    burst = df[df.typology == TYPOLOGY]
    assert burst.event_type.eq("transfer").all()
    per_case = burst.groupby("case_id").size()
    assert per_case.between(30, 40).all()  # illustrative shape: 30 to 40 orders a case
    span = burst.groupby("case_id").event_time.agg(lambda t: (t.max() - t.min()).total_seconds() / 3600)
    assert (span <= 4.5).all(), span.max()  # about four hours
    assert (burst.event_time.dt.dayofweek == 3).all()  # a Thursday
    assert replay["test"].case_id[replay["whole"]].nunique() >= 3  # measured 3 to 6 whole cases in the test window


def test_velocity_rule_beats_amount_at_the_budget(replay):
    y = replay["y"]
    r_rule, r_amt = recall_at_budget(y, replay["rule"], BUDGET), recall_at_budget(y, replay["amount"], BUDGET)
    assert r_rule >= 0.75, r_rule  # measured 0.88 to 0.93
    assert r_amt <= 0.6, r_amt  # measured 0.23 to 0.51: burst orders are blended with honest amounts
    assert r_rule - r_amt >= 0.3


def test_boosting_catches_nearly_every_order_from_the_first_one(replay):
    y, test, whole = replay["y"], replay["test"], replay["whole"]
    assert recall_at_budget(y, replay["gb"], BUDGET) >= 0.9  # measured 0.975 to 1.00
    share_after, first_min = after_first_alert(test, whole, replay["gb"])
    assert share_after >= 0.9, share_after  # measured 0.95 to 0.97: orders placed after the first alert
    assert first_min <= 5.0, first_min  # measured 0: the first order of the burst is already alerted


def test_hand_rules_are_not_better_than_amount_on_events(replay):
    y = replay["y"]
    r_hr, r_amt = recall_at_budget(y, replay["hand_rules"], BUDGET), recall_at_budget(y, replay["amount"], BUDGET)
    assert r_hr <= r_amt + 0.1, (r_hr, r_amt)  # measured 0.24 to 0.42 against 0.23 to 0.51
    assert recall_at_budget(y, replay["gb"], BUDGET) > r_hr + 0.4


def test_amount_alone_alerts_every_case_but_only_part_of_the_orders(replay):
    """A fair statement of the naive baseline: a big order trips it early, yet most orders of the burst stay unalerted."""
    test, whole, y = replay["test"], replay["whole"], replay["y"]
    alerted = alert_mask(np.asarray(replay["amount"], float), budget=BUDGET)
    case_recall = pd.Series(alerted[whole]).groupby(test.case_id.to_numpy()[whole]).max().mean()
    assert case_recall >= 0.9, case_recall  # measured 1.00 on all three seeds
    assert alerted[y].mean() <= 0.6  # measured 0.23 to 0.51


def test_velocity_rule_reads_observable_columns_only():
    import inspect

    src = inspect.getsource(velocity_rule)
    for forbidden in ("is_fraud", "typology", "case_id", "loss_usd", "friendly_fraud"):
        assert forbidden not in src, forbidden
