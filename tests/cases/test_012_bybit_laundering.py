"""Episode 012: a cold-wallet theft split into tranches and layered through fresh wallets, on a simulated replay.

Thresholds come from runs with margin; they were never used to tune the simulator. The world is small (a handful of
thefts per 150k events), so the test pools five seeds fixed in advance (0 to 4); two of them have no theft in the test
period and the notebook says so. The label-list effect on the rules baseline differs by seed (it flips sign on seed 4), so
it is asserted only as one replay (seed 0) and never as a general finding.
"""

from __future__ import annotations

import numpy as np
import pytest
from _case_helpers import recall, score_world

from fraudkernel.eval import alert_mask
from fraudkernel.eval.cases import case_recall, time_to_first_alert

SEEDS = (0, 1, 2, 3, 4)


@pytest.fixture(scope="module")
def worlds():
    return {s: score_world("wallet_layering", seed=s) for s in SEEDS}


@pytest.fixture(scope="module")
def worlds_no_labels():
    return {s: score_world("wallet_layering", seed=s, use_labels=False) for s in SEEDS}


def _pooled(worlds, det, group):
    hit = n = 0
    for _, _, test, s in worlds.values():
        lay = (test.typology == "layering_hop").to_numpy()
        mask = {"all": lay, "hop1": lay & (test.hop == 1).to_numpy(), "later": lay & (test.hop >= 2).to_numpy()}[group]
        alert = alert_mask(s[det], budget=0.01)
        hit, n = hit + int(alert[mask].sum()), n + int(mask.sum())
    return hit / n, n


def test_world_shape(worlds):
    for df, _, _, _ in worlds.values():
        assert set(df.typology) >= {"heist_outflow", "layering_hop", "legit"}
        lay = df[df.typology == "layering_hop"]
        per_theft = lay[lay.hop == 1].groupby("case_id").size()
        assert per_theft.min() >= 12 and per_theft.max() <= 50  # the reported fan-out is about 50 wallets
    assert sum(int((t.typology == "heist_outflow").sum()) for _, _, t, _ in worlds.values()) >= 5


def test_labels_arrive_days_late(worlds):
    for df, *_ in worlds.values():
        lay = df[df.typology == "layering_hop"]
        delay_days = (lay.label_time - lay.event_time).dt.total_seconds() / 86400.0
        assert 3.0 <= delay_days.median() <= 9.0, delay_days.median()


def test_gradient_boosting_follows_the_money_to_later_hops_pooled_over_seeds(worlds, worlds_no_labels):
    """Behaviour features flag the burst and the later hops, with or without the label list, pooled over five seeds."""
    for w in (worlds, worlds_no_labels):
        for group in ("all", "hop1", "later"):
            r, n = _pooled(w, "gradient_boosting", group)
            assert n >= 100, (group, n)
            assert r >= 0.95, (group, r)


def test_amount_only_is_strong_here_and_gradient_boosting_is_at_least_as_good(worlds):
    """Honest about the baseline: the amount rule alerts most laundering events in this world (about 0.89 pooled)."""
    gb, _ = _pooled(worlds, "gradient_boosting", "all")
    amt, _ = _pooled(worlds, "amount_only", "all")
    assert amt >= 0.75, amt
    assert gb >= amt + 0.05, (gb, amt)


def test_every_whole_theft_alerted_before_the_money_finishes_moving(worlds):
    n_cases, before_exit, hours = 0, [], []
    for _, _, test, s in worlds.values():
        done = test[(test.is_fraud == 1) & (test.hop == 0)].case_id  # theft seen from its first event, so cases are whole
        t = test.assign(alert=alert_mask(s["gradient_boosting"], budget=0.01))
        t = t[(t.is_fraud == 1) & t.case_id.isin(done)]
        if t.empty:
            continue
        a = t["alert"].to_numpy()
        assert case_recall(t, a) == 1.0
        ttfa = time_to_first_alert(t, a)
        n_cases += t.case_id.nunique()
        before_exit.append(ttfa["share_before_exit"])
        hours.append(ttfa["median_hours"])
    assert n_cases >= 5
    assert min(before_exit) == 1.0
    assert max(hours) <= 1.0


def test_label_list_effect_on_the_rules_baseline_is_one_replay_seed_0(worlds, worlds_no_labels):
    """Seed 0 only: hand_rules gains on later hops with the label list.

    The effect flips on seed 4, so this is one replay, not a finding.
    """
    _, _, test, s = worlds[0]
    _, _, test_nl, s_nl = worlds_no_labels[0]
    later = ((test.typology == "layering_hop") & (test.hop >= 2)).to_numpy()
    with_list = recall(test, s["hand_rules"], later)
    without = recall(test_nl, s_nl["hand_rules"], later)
    assert with_list >= without + 0.1, (with_list, without)
    assert np.isfinite(with_list)
