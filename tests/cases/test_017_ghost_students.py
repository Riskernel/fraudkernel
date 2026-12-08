"""Episode 017: ghost students, school refunds paid into mule accounts.

The simulated replay is the `ghost_refund` typology of the `funnel_accounts` scenario: mule accounts of one ring,
opened over about two weeks from shared devices, each receive several school-labelled ACH credits from different
schools and forward a share of each credit about a day later (every figure illustrative; the public record is context
for the shape only). An honest student segment in the same world also receives school-labelled credits, so a credit
labelled as a school credit is not enough by itself.

The detector is a one-line rule over the point-in-time feature table, built from the observable columns only: on a
school-labelled credit, the number of distinct counterparties the account has dealt with so far
(`account_id_distinct_counterparty_id`). The accounts are the unit that matters here (a ring is a set of accounts), so
the headline metric is ACCOUNT recall: the share of fraud accounts with at least one alerted fraud row at the
benchmark alert budget. Event recall is asserted beside it. Case recall is not used: a ring spans many accounts, so
one alert inside a big case would count the whole case.

The rule was chosen after exploring seed 0 with the other typology dropped. These tests run it unchanged on seeds 11
to 13, never explored, keeping EVERY row of the world (the other episode's fraud rows stay in and count as negatives).
The truth columns only score the result. Thresholds come from runs on seeds 0 and 11 to 15, with margin; no simulator
setting was tuned to pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.bench import SPEC
from fraudkernel.eval import alert_mask
from fraudkernel.eval.metrics import recall_at_budget
from fraudkernel.features.pit import build_features

N = 100_000
BUDGET = float(SPEC["budget"])  # the benchmark alert budget, imported rather than restated
TYPOLOGY = "ghost_refund"
TRUTH = {"case_id", "typology", "is_fraud", "loss_usd", "hop"}
SCHOOL = 8  # the category code of a school-labelled credit (docs/design.md, section 3.9)


def school_rule(obs: pd.DataFrame, feats: pd.DataFrame) -> np.ndarray:
    """Distinct counterparties an account has dealt with, scored only on school-labelled credits (observable columns)."""
    credit = ((obs.category == SCHOOL) & (obs.event_type.astype(str) == "deposit")).to_numpy()
    return np.where(credit, np.nan_to_num(feats.account_id_distinct_counterparty_id.to_numpy(dtype=float)), 0.0)


def account_recall(df: pd.DataFrame, score: np.ndarray, y: np.ndarray) -> float:
    """Share of fraud accounts with at least one alerted fraud row at the budget (ties broken by a fixed tiny jitter)."""
    s = np.asarray(score, float) + np.random.default_rng(0).random(len(df)) * 1e-9
    hit = pd.Series(alert_mask(s, budget=BUDGET)[y], index=df.account_id.to_numpy()[y]).groupby(level=0).any()
    return float(hit.mean())


@pytest.fixture(scope="module", params=[11, 12, 13])
def replay(request):
    df = fraudkernel.make("funnel_accounts", seed=request.param, n_events=N)  # every row of the world
    obs = fraudkernel.make("funnel_accounts", seed=request.param, n_events=N, view="observable")  # no truth columns
    assert obs.index.equals(df.index)
    feats = build_features(obs, include_raw=True)
    jit = np.random.default_rng(0).random(len(df)) * 1e-9
    y = (df.typology == TYPOLOGY).to_numpy()
    fan = np.minimum(np.nan_to_num(feats.device_id_distinct_account_id.to_numpy(dtype=float)), 20)
    credit = ((obs.category == SCHOOL) & (obs.event_type.astype(str) == "deposit")).to_numpy()
    scores = {
        "rule": school_rule(obs, feats) + jit,
        "amount": obs.amount.to_numpy(dtype=float) + jit,
        "legacy": df.legacy_score.to_numpy(dtype=float) + jit,
        "shared device on school credits": np.where(credit, fan, 0.0) + jit,
    }
    return {"df": df, "obs": obs, "y": y, "scores": scores}


def test_world_has_the_pattern_and_the_other_episode_stays_in(replay):
    df, obs, y = replay["df"], replay["obs"], replay["y"]
    ghost = df[y]
    assert not TRUTH & set(obs.columns)  # the observable view carries no truth columns
    assert set(df.typology.unique()) >= {TYPOLOGY, "fake_id_account", "legit"}  # nothing was dropped
    assert ghost.account_id.nunique() >= 60  # a ring of mule accounts a world (111 on seeds 0 and 11)
    assert ghost.case_id.nunique() >= 5
    credits = ghost[ghost.event_type.astype(str) == "deposit"]
    assert (credits.category == SCHOOL).all()
    assert credits.counterparty_id.nunique() >= 50  # many different schools
    students = df[(df.typology == "legit") & (df.category == SCHOOL)]
    assert students.account_id.nunique() >= 100  # honest students receive school credits too, so the label alone does not decide


def test_rule_finds_most_ghost_accounts_at_the_budget(replay):
    df, y, sc = replay["df"], replay["y"], replay["scores"]
    acct = account_recall(df, sc["rule"], y)
    assert acct >= 0.80, acct  # measured 0.90 to 0.96 on seeds 0 and 11 to 15
    assert (
        recall_at_budget(y, sc["rule"], BUDGET) >= 0.25
    )  # event recall, measured 0.30 to 0.32 (the ceiling is below 1: the signups and forwards carry no school label)


def test_rule_beats_the_naive_baselines_on_accounts(replay):
    df, y, sc = replay["df"], replay["y"], replay["scores"]
    acct = {k: account_recall(df, v, y) for k, v in sc.items()}
    assert acct["rule"] >= acct["amount"] + 0.25, acct  # amount measured 0.51 to 0.57
    assert acct["rule"] >= acct["legacy"] + 0.50, acct  # legacy measured 0.21 to 0.31
    assert acct["rule"] >= acct["shared device on school credits"] + 0.05, (
        acct
    )  # measured 0.69 to 0.94, a close second on one seed


def test_event_recall_is_below_account_recall(replay):
    """One alerted credit is enough to expose an account, so account recall is the more generous of the two; both are reported."""
    df, y, sc = replay["df"], replay["y"], replay["scores"]
    assert recall_at_budget(y, sc["rule"], BUDGET) < account_recall(df, sc["rule"], y)
