"""Episode 014: customers dispute transfers they did not make, and the firm handles every claim the same way.

Each dispute row is scored by the transfer it points at (same account, same payee, same amount, the latest earlier
transfer). Features use observable columns only (never a truth column): a device the account had never used until
minutes before the transfer, a first-time payee, and the payee's distinct senders in the trailing 30 days. Two baselines are
scored. The handling the order describes, every claim alike, so a team that reviews a share of claims at random finds that
share of the genuine ones. And the best one-column rule: transfer size, because takeover transfers are about nine times larger
than honest ones by simulator default (median 400 against 45), and the amount is exempt from blending. On this world the
ranking built on the new-device flag gains no meaningful recall over the amount alone (0.57 to 0.59 against 0.55 to 0.58 at
the share), and the new-device flag with ties broken at random does worse than either, so the catch is not credited to the
device. Thresholds come from runs on seeds 0 to 2, with margin. The firm's equal handling of genuine and honest
claims is a built-in assumption taken from the order, not something this test finds. No simulator setting was tuned to pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import fraudkernel

N = 60_000
SHARE = 0.30  # review the top 30% of claims


def claim_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per dispute: the linked transfer's features, indexed by the dispute's row label."""
    act = df.loc[df.event_type.isin(["transfer", "login", "login_failed"]), ["event_time", "account_id", "device_id"]]
    dev_first = act.groupby(["account_id", "device_id"]).event_time.min().rename("dev_first")
    acct_first = act.groupby("account_id").event_time.min().rename("acct_first")
    tr = df.loc[df.event_type == "transfer", ["event_time", "account_id", "device_id", "counterparty_id", "amount"]]
    tr = tr.join(dev_first, on=["account_id", "device_id"]).join(acct_first, on="account_id")
    day = pd.Timedelta(days=1)
    tr["new_device"] = (tr.event_time - tr.dev_first < day) & (tr.dev_first - tr.acct_first > day)
    first_pay = tr.groupby(["account_id", "counterparty_id"]).event_time.transform("min")
    tr["new_payee"] = first_pay >= tr.event_time
    tr["row"] = tr.index
    keys = ["account_id", "counterparty_id", "amount"]
    disp = df.loc[df.event_type == "dispute", ["event_time", *keys]].reset_index().rename(columns={"index": "drow"})
    link = pd.merge_asof(
        disp.sort_values("event_time"),
        tr.sort_values("event_time")[["event_time", *keys, "new_device", "new_payee", "row"]].rename(
            columns={"event_time": "t_time"}
        ),
        left_on="event_time", right_on="t_time", by=keys, direction="backward",
    )  # fmt: skip
    # distinct accounts that sent to the same payee in the 30 days up to the linked transfer
    pay = tr[["counterparty_id", "event_time", "account_id"]]
    m = link[["row", "counterparty_id", "t_time"]].merge(pay, on="counterparty_id", suffixes=("", "_s"))
    inwin = (m.event_time <= m.t_time) & (m.event_time > m.t_time - pd.Timedelta(days=30))
    fan = m[inwin].groupby("row").account_id.nunique().rename("fanin_30d")
    link = link.join(fan, on="row")
    return link.set_index("drow").sort_index()


def made_whole(df: pd.DataFrame, claims: pd.DataFrame) -> pd.Series:
    """True when a reversal for the same account, payee and amount follows the dispute."""
    rev = df.loc[df.event_type == "reversal", ["account_id", "counterparty_id", "amount"]].drop_duplicates()
    rev["whole"] = True
    keys = ["account_id", "counterparty_id", "amount"]
    out = claims[keys].merge(rev, how="left", on=keys)
    return pd.Series(out.whole.eq(True).to_numpy(dtype=bool), index=claims.index)


def risk(claims: pd.DataFrame) -> np.ndarray:
    """New device first, then first-time payee, then amount (the amount term only breaks ties inside the other two)."""
    return claims.new_device.to_numpy() * 1.0 + 0.3 * claims.new_payee.to_numpy() + 1e-6 * claims.amount.to_numpy()


def recall_at_share(y: np.ndarray, score: np.ndarray, share: float) -> float:
    top = np.argsort(-score, kind="stable")[: int(share * len(y))]
    return float(y[top].sum() / y.sum())


@pytest.fixture(scope="module", params=[0, 1, 2])
def world(request):
    df = fraudkernel.make("unauthorized_claims", seed=request.param, n_events=N)
    claims = claim_table(df)
    claims["genuine"] = df.loc[claims.index, "is_fraud"].to_numpy() == 1  # truth, used only to score
    claims["amount"] = df.loc[claims.index, "amount"]
    claims["account_id"] = df.loc[claims.index, "account_id"]
    claims["counterparty_id"] = df.loc[claims.index, "counterparty_id"]
    return df, claims


def test_world_has_the_pattern(world):
    df, claims = world
    et = df.event_type
    assert {"transfer", "dispute", "chargeback", "reversal", "login_failed"} <= set(et.unique())
    assert 600 <= len(claims) <= 900  # about 750 disputes at 60,000 events (measured 744 to 763)
    assert 0.4 <= claims.genuine.mean() <= 0.6  # about half the claims are genuine (measured 0.50)
    assert claims.row.notna().all()  # every dispute points at a transfer
    unpaid = 1 - (et == "reversal").sum() / (et == "chargeback").sum()
    assert 0.25 <= unpaid <= 0.36, unpaid  # the order's 25 to 36% win rate (measured about 0.30)


def mean_random_tie_recall(y: np.ndarray, flag: np.ndarray) -> float:
    """Recall at the share when only a 0/1 flag ranks and ties break at random (no amount, no payee)."""
    rng = np.random.default_rng(0)
    return float(np.mean([recall_at_share(y, flag * 1.0 + 1e-3 * rng.random(len(y)), SHARE) for _ in range(50)]))


def test_ranking_beats_equal_handling_but_not_the_amount_alone(world):
    _, claims = world
    y = claims.genuine.to_numpy()
    r = recall_at_share(y, risk(claims), SHARE)
    rng = np.random.default_rng(0)
    base = np.mean([recall_at_share(y, rng.random(len(y)), SHARE) for _ in range(50)])  # every claim alike
    assert abs(base - SHARE) <= 0.03, base
    # the ceiling is 0.60: 30% of claims can hold at most 0.30 / 0.50 of the genuine ones
    assert r >= 0.5, r  # measured 0.57 to 0.59
    assert r - base >= 0.2
    top = np.argsort(-risk(claims), kind="stable")[: int(SHARE * len(y))]
    assert y[top].mean() >= 0.95  # precision of the review queue (measured 0.98 to 1.00)
    assert roc_auc_score(y, risk(claims)) >= 0.9  # measured 0.97

    # the honest bar: the best one-column rule is the transfer size, and the ranking has no meaningful gain over it
    amount = claims.amount.to_numpy(float)
    r_amount = recall_at_share(y, amount, SHARE)
    assert r_amount >= 0.5, r_amount  # measured 0.55 to 0.58
    assert r_amount - base >= 0.2
    assert abs(r - r_amount) <= 0.05, (r, r_amount)  # measured gap 0.006 to 0.02: no meaningful gain over the amount
    auc_risk, auc_amount = roc_auc_score(y, risk(claims)), roc_auc_score(y, amount)
    assert auc_amount >= 0.95  # measured 0.966 to 0.971
    assert abs(auc_risk - auc_amount) <= 0.02, (auc_risk, auc_amount)  # measured gap 0.004 to 0.009


def test_new_device_flag_alone_does_not_carry_the_catch(world):
    """The flag with random ties (no amount tie-break) misses the 0.5 floor: the size of the transfer does the work."""
    _, claims = world
    y = claims.genuine.to_numpy()
    r_flag = mean_random_tie_recall(y, claims.new_device.to_numpy())
    r_amount = recall_at_share(y, claims.amount.to_numpy(float), SHARE)
    assert r_flag < 0.55, r_flag  # measured 0.48 to 0.50, below the 0.5 floor the full ranking clears
    assert r_flag < r_amount, (r_flag, r_amount)
    assert roc_auc_score(y, claims.new_device.to_numpy()) <= 0.9  # measured 0.86 to 0.87, against 0.97 for amount


def test_new_device_alone_separates_genuine_from_honest(world):
    _, claims = world
    y = claims.genuine.to_numpy()
    nd = claims.new_device.to_numpy()
    assert nd[y].mean() >= 0.8  # measured 0.91 to 0.93 (the rest are accounts with no history before the takeover)
    assert nd[~y].mean() <= 0.3  # measured 0.18 to 0.20 (honest people also use a new phone)


def test_payee_signals_are_weak_here(world):
    """Reported, not hoped: first-time payee is near uninformative and busy honest payees invert fan-in."""
    _, claims = world
    y = claims.genuine.to_numpy()
    assert abs(roc_auc_score(y, claims.new_payee.to_numpy()) - 0.5) <= 0.1  # measured 0.52 to 0.54
    assert roc_auc_score(y, claims.fanin_30d.to_numpy()) < 0.5  # measured 0.22 to 0.25: lower for the takeover payees


def test_handling_is_equal_by_construction(world):
    df, claims = world
    whole = made_whole(df, claims).to_numpy()
    y = claims.genuine.to_numpy()
    assert abs(whole[y].mean() - whole[~y].mean()) <= 0.12  # same process for both, so same outcome up to noise


def test_rule_reads_observable_columns_only():
    import inspect

    src = inspect.getsource(claim_table) + inspect.getsource(made_whole) + inspect.getsource(risk)
    for forbidden in ("is_fraud", "typology", "case_id", "loss_usd", "observed_label", "friendly_fraud"):
        assert forbidden not in src, forbidden
