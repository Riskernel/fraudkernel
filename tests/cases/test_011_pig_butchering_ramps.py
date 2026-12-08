"""Episode 011: fiat on-ramp scam victims and a bank-insider bulk wire run on a simulated replay.

Every score is computed at 150k events, the size the helper and the notebook run, on seeds 0 to 2. Thresholds come from
those runs with margin; they were never used to tune the simulator. The baselines are the hand-written rule set and the
amount alone (the best one-column rule here).
"""

from __future__ import annotations

import numpy as np
import pytest
from _case_helpers import recall, score_world


@pytest.fixture(scope="module", params=[0, 1, 2], ids=lambda s: f"seed{s}")
def world(request):
    return score_world("ramp_scam_wires", seed=request.param)


def test_world_has_both_typologies(world):
    df, _, test, _ = world
    assert set(df.typology) >= {"ramp_scam", "insider_wires", "legit"}
    assert (test.typology == "ramp_scam").sum() >= 20 and (test.typology == "insider_wires").sum() >= 5
    assert 0 < df.is_fraud.mean() < 0.01


def test_gradient_boosting_beats_the_baselines_on_victim_events(world):
    _, _, test, s = world
    victims = (test.typology == "ramp_scam").to_numpy()
    gb, amt, hr = (recall(test, s[k], victims) for k in ("gradient_boosting", "amount_only", "hand_rules"))
    assert gb >= 0.65, gb  # measured 0.78 to 0.87 over seeds 0 to 2
    assert gb >= amt + 0.2, (gb, amt)  # amount alone: 0.43 to 0.46
    assert gb >= hr + 0.1, (gb, hr)  # hand rules: 0.26 to 0.52


def test_gradient_boosting_beats_the_baselines_over_all_fraud(world):
    _, _, test, s = world
    gb, amt, hr = (recall(test, s[k]) for k in ("gradient_boosting", "amount_only", "hand_rules"))
    assert gb >= 0.70, gb  # measured 0.79 to 0.87 over seeds 0 to 2
    assert gb >= amt + 0.1, (gb, amt)  # amount alone: 0.52 to 0.60
    assert gb >= hr, (gb, hr)  # hand rules: 0.42 to 0.58


def test_insider_wires_are_caught_by_amount_alone(world):
    """The row's claim: the insider run needs no extra feature in this world, because its size (1.4 to 10.3 million
    against a desk whose usual wire is small) already puts every wire inside the 1% queue."""
    _, _, test, s = world
    ins = (test.typology == "insider_wires").to_numpy()
    assert ins.sum() >= 5
    assert recall(test, s["amount_only"], ins) == 1.0  # measured 1.00 on seeds 0 to 2 (14 to 31 wires in the test period)
    assert recall(test, s["gradient_boosting"], ins) >= 0.75  # measured 0.86 to 1.00; hand rules (0.87 to 1.00) are not claimed


def test_insider_wires_stand_out_against_the_desks_own_history(world):
    """The account's amount over its own prior mean (a trailing-window feature) is large for the insider run."""
    df, X, _, _ = world
    ins = (df.typology == "insider_wires").to_numpy()
    r = X["account_id_amt_ratio"].to_numpy()
    assert np.nanmedian(r[ins]) >= 5.0  # measured 12.2 to 17.0 over seeds 0 to 2
    assert np.nanmedian(r[(df.typology == "legit").to_numpy()]) < 1.0


def test_victims_grow_their_payments_from_a_trial_size(world):
    """Trial-then-escalate: within a case, the largest transfer is at least 5x the first, and the first is small."""
    df, *_ = world
    v = df[df.typology == "ramp_scam"]
    v = v[v.event_type == "transfer"].sort_values(["case_id", "event_time"])
    g = v.groupby("case_id").amount
    ratio = (g.max() / g.first()).median()
    assert ratio >= 5.0, ratio
    assert g.first().median() < 500.0
