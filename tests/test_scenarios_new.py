"""Tests for the credit bust-out and refund abuse scenarios and the label anchor they rely on.

Generation is a pure function of (scenario, seed, n_events, options), so there is no shared or
concurrent state to test; determinism itself is covered for both scenarios by tests/test_sim.py.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.sim import DEFAULT_LABEL_SPECS

N = 60_000


@pytest.fixture(scope="module")
def bust() -> pd.DataFrame:
    return fraudkernel.make("credit_bust_out", seed=2, n_events=N, horizon_days=540)


@pytest.fixture(scope="module")
def refund() -> pd.DataFrame:
    return fraudkernel.make("refund_abuse", seed=2, n_events=N)


# ---- existing scenarios must not move --------------------------------------------------------
GOLDEN = {  # (fraud events, sum of amount, labelled events, sum of loss_usd) at seed 0, 20_000 events
    "cnp_card_testing": (200, 3555849.36, 435, 20920.67),
    "app_scam_mules": (100, 4839715.5, 340, 47352.85),
    "ato_payout_change": (94, 738519.28, 312, 5938.19),
    "promo_abuse": (586, 543893.94, 768, 2812.0),
}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_existing_scenarios_are_unchanged_by_the_new_typologies(name):
    d = fraudkernel.make(name, seed=0, n_events=20_000)
    got = (int(d.is_fraud.sum()), round(float(d.amount.sum()), 2), int(d.observed_label.notna().sum()),
           round(float(d.loss_usd.sum()), 2))  # fmt: skip
    assert got == GOLDEN[name]


# ---- credit bust-out ---------------------------------------------------------------------------
def test_bust_out_stages_are_ordered_and_never_repaid(bust):
    f = bust[bust.typology == "bust_out"]
    assert f.case_id.nunique() > 50
    g = f.groupby("case_id")
    build_end = f[f.hop == 0].groupby("case_id").event_time.max()
    pump = f[f.hop == 1].groupby("case_id").event_time.min()
    run_start = f[f.hop == 2].groupby("case_id").event_time.min()
    assert (g.hop.nunique() == 3).all()
    assert (build_end <= pump).all() and (pump <= run_start).all()
    pays = f[f.event_type == "payment"].groupby("case_id").event_time.max()
    assert (pays < pump.reindex(pays.index)).all()  # no payment after the limit is raised


def test_bust_out_runup_spends_about_the_new_limit(bust):
    f = bust[bust.typology == "bust_out"]
    limit = f[f.event_type == "limit_increase"].groupby("case_id").amount.sum() + 1000.0
    run = f[f.hop == 2].groupby("case_id").amount.sum()
    ratio = (run / limit).dropna()
    assert 0.8 < ratio.min() and ratio.max() < 1.25 and 0.9 < ratio.median() < 1.1


def test_bust_out_loss_is_only_on_runup_charges(bust):
    lossy = bust[bust.loss_usd > 0]
    assert (lossy.typology == "bust_out").all() and (lossy.hop == 2).all() and (lossy.event_type == "purchase").all()
    runup = bust[(bust.typology == "bust_out") & (bust.hop == 2)]
    assert (runup.loss_usd > 0).all()
    assert bust[(bust.typology == "bust_out") & (bust.hop < 2)].loss_usd.eq(0).all()


def test_bust_out_report_labels_follow_the_last_runup_charge(bust):
    """The whole point of the scenario: nobody reports the identity before the loss is done."""
    f = bust[(bust.typology == "bust_out") & (bust.label_source == "report")]
    assert f.case_id.nunique() > 20
    last_run = bust[(bust.typology == "bust_out") & (bust.hop == 2)].groupby("case_id").event_time.max()
    first_report = f.groupby("case_id").label_time.min()
    assert (first_report > last_run.reindex(first_report.index)).all()
    lag = (first_report - last_run.reindex(first_report.index)).dt.days
    assert lag.min() >= 30 and lag.max() <= 271 and 40 < lag.median() < 160


def test_anchor_end_is_what_delays_the_report():
    """Break the exact thing: with anchor_end off, reports can precede the identity's last run-up charge."""
    specs = dict(DEFAULT_LABEL_SPECS)
    specs["bust_out"] = replace(specs["bust_out"], anchor_end=False)
    d = fraudkernel.make("credit_bust_out", seed=2, n_events=N, horizon_days=540, label_specs=specs)
    f = d[(d.typology == "bust_out") & (d.label_source == "report")]
    last_run = d[(d.typology == "bust_out") & (d.hop == 2)].groupby("case_id").event_time.max()
    first = f.groupby("case_id").label_time.min()
    assert (first <= last_run.reindex(first.index)).any()


def test_honest_customers_overlap_the_bust_out_story(bust):
    legit = bust[bust.typology == "legit"]
    assert (legit.event_type == "limit_increase").sum() > 0  # honest limit increases exist
    pays = legit[legit.event_type == "payment"]
    assert len(pays) > 1000 and pays.amount.nunique() > 100
    big = legit[(legit.event_type == "purchase") & (legit.amount >= 200)]
    per_user_week = big.groupby(["account_id", big.event_time.dt.isocalendar().week.values]).size()
    assert (per_user_week >= 3).any()  # an honest spending burst: 3+ large charges in one week
    run = bust[(bust.typology == "bust_out") & (bust.hop == 2)]
    sham = ~run.counterparty_id.isin(
        set(legit.counterparty_id)
    )  # merchants honest traffic never uses (ids are permuted, so no range)
    assert 0.5 < sham.mean() < 0.9  # most, not all, run-up charges hit the ring's sham merchants


def test_bust_out_zero_fraud_and_tiny_inputs():
    d = fraudkernel.make("credit_bust_out", seed=0, n_events=2000, fraud_rate=0.0)
    assert len(d) == 2000 and d.is_fraud.sum() == 0 and d.loss_usd.sum() == 0
    with pytest.raises(ValueError, match="at least 1000"):
        fraudkernel.make("credit_bust_out", seed=0, n_events=999)
    crowded = fraudkernel.make("credit_bust_out", seed=0, n_events=1000, fraud_rate=0.99)  # fraud crowds out honest traffic
    assert len(crowded) == 1000 and (crowded.typology == "legit").sum() > 0


# ---- refund abuse ---------------------------------------------------------------------------------
def test_refund_service_refunds_match_purchases_to_the_cent(refund):
    f = refund[refund.typology == "refund_service"]
    p = f[f.event_type == "purchase"].set_index(["case_id", "event_id"])
    r = f[f.event_type == "refund"]
    assert len(p) == len(r) > 300
    pc = f[f.event_type == "purchase"].groupby("case_id").amount.apply(lambda s: sorted(s.round(2)))
    rc = r.groupby("case_id").amount.apply(lambda s: sorted(s.round(2)))
    assert (pc == rc.reindex(pc.index)).all()
    # every refund follows its purchase and the customer is an ordinary account that also shops honestly
    first_p = f[f.event_type == "purchase"].groupby("case_id").event_time.min()
    first_r = r.groupby("case_id").event_time.min()
    assert (first_r > first_p.reindex(first_r.index)).all()
    accounts = f.account_id.unique()
    assert refund[(refund.typology == "legit") & refund.account_id.isin(accounts)].shape[0] > 0


def test_refund_service_insider_terminals_are_shared_and_also_serve_honest_refunds(refund):
    ref = refund[refund.event_type == "refund"]
    shared = ref.groupby("device_id").account_id.nunique()
    term = ref[
        ref.device_id.isin(shared[shared >= 20].index)
    ]  # terminals: devices many unrelated accounts refund on (ids are permuted)
    fraud_term = term[term.is_fraud == 1]
    assert 0.2 < len(fraud_term) / (ref.is_fraud == 1).sum() < 0.4
    assert fraud_term.device_id.nunique() <= 3
    assert (term.is_fraud == 0).sum() > 0  # honest in-store refunds use terminals too
    assert fraud_term.account_id.nunique() > 30  # one terminal, many unrelated customers


def test_order_reset_pays_the_same_order_again_and_again(refund):
    pay = refund[refund.event_type == "driver_payout"]
    per_order = pay.groupby("counterparty_id").size()
    fraud_orders = pay[pay.typology == "order_reset"].counterparty_id.unique()
    honest_orders = pay[pay.typology == "legit"].counterparty_id.unique()
    assert len(fraud_orders) >= 10 and per_order[fraud_orders].min() >= 6
    assert per_order[honest_orders].max() <= 2  # honest re-dispatch pays a second driver, no more
    assert (per_order[honest_orders] == 2).any()
    f = pay[pay.typology == "order_reset"]
    gaps = f.sort_values("event_time").groupby("counterparty_id").event_time.diff().dt.total_seconds().dropna()
    assert gaps.median() < 600  # minutes apart, per the reset loop
    assert f.groupby("case_id").account_id.nunique().between(3, 6).all()  # a few driver accounts per operator


def test_refund_loss_only_where_money_leaves(refund):
    lossy = refund[refund.loss_usd > 0]
    ok = ((lossy.typology == "refund_service") & (lossy.event_type == "refund")) | (
        (lossy.typology == "order_reset") & (lossy.event_type == "driver_payout")
    )
    assert ok.all() and lossy.typology.nunique() == 2
    assert refund[(refund.typology == "refund_service") & (refund.event_type == "purchase")].loss_usd.eq(0).all()


def test_refund_service_report_labels_follow_the_last_refund(refund):
    f = refund[(refund.typology == "refund_service") & (refund.label_source == "report")]
    assert f.case_id.nunique() > 50
    last = refund[refund.typology == "refund_service"].groupby("case_id").event_time.max()
    first = f.groupby("case_id").label_time.min()
    assert (first > last.reindex(first.index)).all()


def test_honest_refunds_have_a_serial_returner_tail(refund):
    legit = refund[refund.typology == "legit"]
    buys = legit[legit.event_type == "purchase"].groupby("account_id").size()
    refs = legit[legit.event_type == "refund"].groupby("account_id").size().reindex(buys.index).fillna(0)
    rate = (refs / buys)[buys >= 5]
    assert rate.max() > 0.25 and rate.median() < 0.15  # a few serial returners, most customers rarely return


def test_refund_abuse_edge_cases():
    d = fraudkernel.make("refund_abuse", seed=0, n_events=2000, fraud_rate=0.0)
    assert len(d) == 2000 and d.is_fraud.sum() == 0
    small = fraudkernel.make("refund_abuse", seed=1, n_events=1000)  # too small for order_reset loops: skipped
    assert len(small) == 1000 and set(small.typology.unique()) <= {"legit", "refund_service", "order_reset"}
    with pytest.raises(ValueError):
        fraudkernel.make("refund_abuse", seed=0, n_events=999)


@pytest.mark.parametrize("name", ["credit_bust_out", "refund_abuse"])
def test_friendly_fraud_option_is_accepted_and_inert(name):
    d = fraudkernel.make(name, seed=0, n_events=5000, friendly_fraud_rate=0.05)
    assert not d.friendly_fraud.any()  # no eligible honest events in these scenarios
    assert np.isfinite(d.amount).all()
