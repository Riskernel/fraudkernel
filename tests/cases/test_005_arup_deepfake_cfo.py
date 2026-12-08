"""Episode 005: a finance employee is talked into a series of large wires to a few new accounts over about a week.

The simulated replay is the `impersonated_transfer` typology of the `wire_bursts` scenario: the payer's own user sends
10 to 20 large wires to 3 to 6 beneficiaries over about seven days (every figure illustrative; the public record is context
for the shape only, and says nothing on whether the real payees were new). The named detector is the registered
`gradient_boosting` baseline on the point-in-time feature table (account velocity and distinct-beneficiary counts over 24
hours and 7 days), fitted on the first 60% of time. The naive baseline is a bare amount ranking, and the registered
`hand_rules` engine is shown beside it. Features use observable columns only; the truth columns (`typology`, `case_id`)
only score the result. Thresholds come from runs on seeds 0 to 2, with margin; no simulator setting was tuned to pass.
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
TYPOLOGY = "impersonated_transfer"


def _case_recall(test: pd.DataFrame, cases: np.ndarray, score: np.ndarray) -> float:
    alerted = alert_mask(np.asarray(score, float), budget=BUDGET)
    return float(pd.Series(alerted[cases]).groupby(test.case_id.to_numpy()[cases]).max().mean())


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
    whole = ((test.typology == TYPOLOGY) & ~test.case_id.isin(train_cases)).to_numpy()
    return {
        "df": df,
        "test": test,
        "y": (test.typology == TYPOLOGY).to_numpy(),
        "whole": whole,
        "gb": model.score(feats.iloc[split.test_idx]),
        "rules": HandRules().fit(raw).score(raw)[split.test_idx],
        "amount": obs.amount.to_numpy()[split.test_idx],
        "obs": obs,
    }


def test_world_has_the_pattern(replay):
    df = replay["df"]
    series = df[df.typology == TYPOLOGY]
    assert series.event_type.eq("transfer").all()
    assert 150 <= len(series) <= 450  # measured 268 at seed 0 (illustrative shape: 10 to 20 payments a case)
    per_case = series.groupby("case_id").size()
    assert per_case.between(10, 20).all()
    assert series.groupby("case_id").counterparty_id.nunique().between(3, 6).all()
    assert replay["whole"].sum() >= 20  # whole cases in the test window have events to catch
    assert replay["test"].case_id[replay["whole"]].nunique() >= 5  # measured 6 to 7


def test_boosting_beats_amount_at_the_budget(replay):
    y, gb, amount = replay["y"], replay["gb"], replay["amount"]
    r_gb, r_amt = recall_at_budget(y, gb, BUDGET), recall_at_budget(y, amount, BUDGET)
    assert r_gb >= 0.6, r_gb  # measured 0.81 to 0.93
    assert r_amt <= 0.1, r_amt  # measured 0.00 to 0.02: payments are blended with honest amounts, so size gives nothing away
    assert r_gb - r_amt >= 0.5


def test_boosting_alerts_every_whole_case_while_amount_alerts_none_or_few(replay):
    test, whole = replay["test"], replay["whole"]
    c_gb = _case_recall(test, whole, replay["gb"])
    c_amt = _case_recall(test, whole, replay["amount"])
    assert c_gb >= 0.85, c_gb  # measured 1.00 on all three seeds
    assert c_amt <= 0.35, c_amt  # measured 0.00 to 0.29
    assert c_gb - c_amt >= 0.5


def test_hand_rules_beside_amount_is_weak_on_events(replay):
    y = replay["y"]
    r_rules = recall_at_budget(y, replay["rules"], BUDGET)
    assert r_rules <= 0.3, r_rules  # measured 0.07 to 0.13: the registered rules alone do not catch the series
    assert recall_at_budget(y, replay["gb"], BUDGET) > r_rules + 0.4


def test_the_velocity_features_separate_the_series_from_honest_traffic(replay):
    df = replay["df"]
    feats = build_features(replay["obs"])
    m = (df.typology == TYPOLOGY).to_numpy()
    honest = (df.is_fraud == 0).to_numpy()
    for col, factor in (("account_id_cnt_7d", 3.0), ("account_id_amt_7d", 100.0)):
        assert np.nanmedian(feats[col].to_numpy()[m]) >= factor * max(np.nanmedian(feats[col].to_numpy()[honest]), 1.0), col
    # measured: 7-day payment count median 8 against 1; 7-day amount median 40,000 to 64,000 against about 65


def test_detector_inputs_are_observable_columns_only():
    import inspect

    src = inspect.getsource(build_features)
    for forbidden in ("is_fraud", "typology", "case_id", "loss_usd", "friendly_fraud"):
        assert forbidden not in src.replace("use_labels", ""), forbidden
