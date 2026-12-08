"""Episode 013: fake-ID accounts opened in a batch, funded from outside, emptied within hours.

The simulated replay is the `fake_id_account` typology of the `funnel_accounts` scenario: an operator opens a batch of
accounts over a few days from a small device pool behind proxy IPs; each account is funded by ACH from outside and
moves most of it out within hours to destinations the operator shares (every figure illustrative; the public record is
context for the shape only). The identity documents, the vendor check result and any template forensics are not in
this data; only account and money events are.

The detector is a rule over the point-in-time feature table, built from the observable columns only: on a transfer,
the number of accounts that have used the same device (`device_id_distinct_account_id`, capped at 20) times a recency
weight from the seconds since the account's previous event (`account_id_secs_since_prev`: a transfer right after a
credit scores high). The accounts are the unit that matters (a batch is a set of accounts), so the headline metric is
ACCOUNT recall: the share of fraud accounts with at least one alerted fraud row at the benchmark alert budget. Event
recall is asserted beside it. Case recall is not used: a batch spans many accounts, so one alert inside a big case
would count the whole case.

The rule was chosen after exploring seed 0 with the other typology dropped, and it is weaker on fresh worlds than it
looked there (account recall 0.86 on seed 0, 0.57 to 0.76 on seeds 11 to 15). These tests run it unchanged on seeds 11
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
TYPOLOGY = "fake_id_account"
TRUTH = {"case_id", "typology", "is_fraud", "loss_usd", "hop"}


def recency(obs: pd.DataFrame, feats: pd.DataFrame) -> np.ndarray:
    """On a transfer, 1 / (1 + hours since the account's previous event); zero on every other event (observable columns)."""
    secs = np.nan_to_num(feats.account_id_secs_since_prev.to_numpy(dtype=float), nan=1e9)
    return np.where((obs.event_type.astype(str) == "transfer").to_numpy(), 1.0 / (1.0 + secs / 3600.0), 0.0)


def fan_rule(obs: pd.DataFrame, feats: pd.DataFrame) -> np.ndarray:
    """Shared-device fan-in (accounts per device, capped at 20) times the recency weight."""
    fan = np.minimum(np.nan_to_num(feats.device_id_distinct_account_id.to_numpy(dtype=float)), 20)
    return recency(obs, feats) * fan


def account_recall(df: pd.DataFrame, score: np.ndarray, y: np.ndarray) -> float:
    """Share of fraud accounts with at least one alerted fraud row at the budget."""
    hit = (
        pd.Series(alert_mask(np.asarray(score, float), budget=BUDGET)[y], index=df.account_id.to_numpy()[y])
        .groupby(level=0)
        .any()
    )
    return float(hit.mean())


@pytest.fixture(scope="module", params=[11, 12, 13])
def replay(request):
    df = fraudkernel.make("funnel_accounts", seed=request.param, n_events=N)  # every row of the world
    obs = fraudkernel.make("funnel_accounts", seed=request.param, n_events=N, view="observable")  # no truth columns
    assert obs.index.equals(df.index)
    feats = build_features(obs, include_raw=True)
    jit = np.random.default_rng(0).random(len(df)) * 1e-9  # fixed tie-break
    scores = {
        "rule": fan_rule(obs, feats) + jit,
        "fast transfer only": recency(obs, feats) + jit,
        "amount": obs.amount.to_numpy(dtype=float) + jit,
        "legacy": df.legacy_score.to_numpy(dtype=float) + jit,
    }
    return {"df": df, "obs": obs, "y": (df.typology == TYPOLOGY).to_numpy(), "scores": scores}


def test_world_has_the_pattern_and_the_other_episode_stays_in(replay):
    df, obs, y = replay["df"], replay["obs"], replay["y"]
    fake = df[y]
    assert not TRUTH & set(obs.columns)  # the observable view carries no truth columns
    assert set(df.typology.unique()) >= {TYPOLOGY, "ghost_refund", "legit"}  # nothing was dropped
    assert fake.account_id.nunique() >= 100  # a batch of accounts a world (200 on seed 11)
    assert fake.case_id.nunique() >= 4
    assert set(fake.event_type.astype(str)) == {"signup", "deposit", "transfer"}
    # design.md 3.9: each account takes one device from the operator's pool (one sixth of the batch size); then the realism
    # blend (design.md 3.6) gives a share of fraud rows a one-off device (anti-detect browser), so an account can show
    # several device ids. Those one-off ids belong to one account; the pool ids are the ones several accounts share.
    users = fake.groupby("device_id").account_id.nunique()
    pooled = fake[fake.device_id.map(users) >= 2]
    assert pooled.groupby("account_id").device_id.nunique().max() == 1  # at most one pool device per account
    assert pooled.groupby("case_id").device_id.nunique().max() < fake.groupby("case_id").account_id.nunique().max()
    assert len(pooled) / len(fake) >= 0.40  # most rows still sit on the shared pool: the blend one-offs are a minority


def test_rule_finds_part_of_the_batch_accounts_at_the_budget(replay):
    df, y, sc = replay["df"], replay["y"], replay["scores"]
    acct = account_recall(df, sc["rule"], y)
    assert acct >= 0.45, acct  # measured 0.57 to 0.76 on seeds 11 to 15 (0.86 on explored seed 0)
    assert (
        recall_at_budget(y, sc["rule"], BUDGET) >= 0.12
    )  # event recall, measured 0.18 to 0.26: most fraud rows are signups and credits the rule does not score


def test_rule_beats_the_naive_baselines_on_accounts(replay):
    df, y, sc = replay["df"], replay["y"], replay["scores"]
    acct = {k: account_recall(df, v, y) for k, v in sc.items()}
    assert acct["rule"] >= acct["legacy"] + 0.35, acct  # legacy measured 0.11 to 0.17
    assert acct["rule"] >= acct["fast transfer only"] + 0.10, acct  # fast transfers alone measured 0.40 to 0.45
    assert acct["amount"] <= 0.10, acct  # size ranks almost none of them: measured 0.00 to 0.03
    assert recall_at_budget(y, sc["rule"], BUDGET) > recall_at_budget(y, sc["fast transfer only"], BUDGET)


def test_event_recall_is_below_account_recall(replay):
    """One alerted transfer exposes an account, so account recall is the more generous of the two; both are reported."""
    df, y, sc = replay["df"], replay["y"], replay["scores"]
    assert recall_at_budget(y, sc["rule"], BUDGET) < account_recall(df, sc["rule"], y)
