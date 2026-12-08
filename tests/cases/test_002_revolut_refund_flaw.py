"""Episode 002: a declined card payment comes back as a refund credit, and the credit leaves as cash at ATMs.

The named check is a refund reconciliation: a `refund` row with no earlier settled `purchase` by the same account at the same
counterparty, for at least the refund amount, within 90 days, is unmatched. The baseline is the registered `hand_rules`
engine on the point-in-time feature table. Both use observable columns only (never a truth column); the truth columns
score the result. Thresholds come from runs on seeds 0 to 2, with margin; no simulator setting was tuned to pass.
"""

from __future__ import annotations

import pandas as pd
import pytest

import fraudkernel
from fraudkernel.detectors.baselines import HandRules
from fraudkernel.eval.metrics import recall_at_budget
from fraudkernel.features.pit import build_features

N = 60_000
BUDGET = 0.01  # the benchmark alert budget: 1% of events


def unmatched_refunds(df: pd.DataFrame, window_days: int = 90) -> pd.Series:
    """1.0 on a refund row with no earlier settled purchase (same account, same counterparty, amount >= refund)."""
    cols = ["account_id", "counterparty_id", "event_time", "amount"]
    pur = df.loc[df.event_type == "purchase", cols]
    ref = df.loc[df.event_type == "refund", cols].reset_index().rename(columns={"index": "row"})
    m = ref.merge(pur, on=["account_id", "counterparty_id"], how="left", suffixes=("", "_p"))
    gap = m.event_time - m.event_time_p
    ok = (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(days=window_days)) & (m.amount_p >= m.amount - 0.005)
    out = pd.Series(0.0, index=df.index)
    out.loc[ref.row[~ref.row.isin(m.row[ok])]] = 1.0
    return out


def cash_within(df: pd.DataFrame, hours: float = 2.0) -> pd.Series:
    """Cash withdrawn by the same account within `hours` after each refund row, in dollars."""
    ref = df.loc[df.event_type == "refund", ["account_id", "event_time"]].reset_index().rename(columns={"index": "row"})
    wd = df.loc[df.event_type == "withdrawal", ["account_id", "event_time", "amount"]]
    m = ref.merge(wd, on="account_id", suffixes=("", "_w"))
    gap = m.event_time_w - m.event_time
    m = m[(gap >= pd.Timedelta(0)) & (gap <= pd.Timedelta(hours=hours))]
    out = pd.Series(0.0, index=df.index)
    tot = m.groupby("row").amount.sum()
    out.loc[tot.index] = tot.to_numpy()
    return out


@pytest.fixture(scope="module", params=[0, 1, 2])
def world(request):
    return fraudkernel.make("declined_refund_cashout", seed=request.param, n_events=N)


def test_world_has_the_pattern(world):
    et = world.event_type
    assert {"auth", "refund", "withdrawal", "purchase"} <= set(et.unique())
    fraud_refund = (world.is_fraud == 1) & (et == "refund")
    assert 150 <= fraud_refund.sum() <= 320  # about 220 credits at 60,000 events (measured 220 to 228)


def test_reconciliation_beats_hand_rules_at_the_budget(world):
    y = ((world.is_fraud == 1) & (world.event_type == "refund")).to_numpy()  # the credit is the loss event
    rule = unmatched_refunds(world)
    score = rule.to_numpy() + 1e-9 * world.amount.to_numpy()  # ties break toward larger amounts
    feats = build_features(world, include_raw=True)
    base = HandRules().fit(feats).score(feats)
    r_rule, r_base = recall_at_budget(y, score, BUDGET), recall_at_budget(y, base, BUDGET)
    assert r_rule >= 0.95, r_rule  # measured 1.00
    assert r_base <= 0.85, r_base  # measured 0.67 to 0.71
    assert r_rule - r_base >= 0.15
    flagged = rule.to_numpy() > 0
    assert y[flagged].mean() >= 0.95  # precision of the flag, measured 1.00


def test_cash_out_confirms_but_is_not_needed_to_catch(world):
    y = ((world.is_fraud == 1) & (world.event_type == "refund")).to_numpy()
    rule = unmatched_refunds(world).to_numpy() > 0
    cash = cash_within(world).to_numpy()
    credit = world.amount.to_numpy()
    confirmed = rule & (cash >= 0.5 * credit)
    assert confirmed[y].mean() >= 0.9  # measured 1.00: the credit is cashed out within 2 hours
    honest_cash = ((cash > 0) & ~y & (world.event_type == "refund").to_numpy()).sum()
    assert honest_cash <= 20  # honest refunds are rarely followed by cash within 2 hours (measured 5 to 8)


def test_first_alert_leaves_most_fraud_dollars_unspent(world):
    fr = world[(world.is_fraud == 1) & (world.event_type == "refund")].sort_values("event_time")
    k = fr.groupby("case_id").cumcount()
    after = fr.amount[k > 0].sum() / fr.amount.sum()
    assert after >= 0.6, after  # the rule fires on the first credit of a case (measured 0.75 to 0.80)


def test_rule_reads_observable_columns_only():
    import inspect

    src = inspect.getsource(unmatched_refunds) + inspect.getsource(cash_within)
    for forbidden in ("is_fraud", "typology", "case_id", "loss_usd", "observed_label", "friendly_fraud"):
        assert forbidden not in src, forbidden
