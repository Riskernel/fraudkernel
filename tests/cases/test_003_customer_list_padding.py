"""Episode 003, the padded customer list: a burst rule on the sign-up table beats a random sample and the best one-column
rule, and the audit-date check lines up with what the rule flagged.

The world is the episode scenario (sim/scenarios/customer_list_padding.py): honest growth, one 72-hour batch of script-written
sign-ups. The missing device, IP and session on the padded rows are the simulator's own illustrative choice (INFERENCE, not
public record), and they make the padded rows separable on those columns by construction, so the headline is the burst rule
alone, scored on seeds 0 to 2 against two baselines: a random sample and the best one-column rule. Thresholds below come
from runs on seeds 0 to 2 with margin; the simulator was not tuned to them. The truth column
(is_fraud) is used only to score. signup_burst is point-in-time and may feed a detector; existence_sample reads later events,
so it lives in eval/audit_sample.py and nothing but this test file and the notebook imports it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fraudkernel
from fraudkernel.eval import alert_mask, recall_at_budget
from fraudkernel.eval.audit_sample import existence_sample
from fraudkernel.features.registry import signup_burst
from fraudkernel.sim import core

N = 100_000
HORIZON = 360
BUDGET = 0.01
SRC = Path(fraudkernel.__file__).resolve().parent


@pytest.fixture(scope="module")
def world() -> pd.DataFrame:
    return fraudkernel.make("customer_list_padding", seed=0, n_events=N, horizon_days=HORIZON)


@pytest.fixture(scope="module")
def burst(world) -> pd.DataFrame:
    return signup_burst(world)


# ---- the scenario ---------------------------------------------------------------------------
def test_scenario_is_an_episode_scenario_not_a_benchmark_one(world):
    assert "customer_list_padding" in core.EPISODE_SCENARIOS
    assert "customer_list_padding" not in core.SCENARIOS
    assert "customer_list_padding" not in fraudkernel.list_scenarios()
    assert "customer_list_padding" in fraudkernel.list_scenarios(episodes=True)
    assert len(world) == N


def test_padded_rows_are_one_72_hour_batch_of_lone_sign_ups(world):
    pad = world[world.typology == "padded_signup"]
    assert len(pad) == int(N * 0.01)
    assert (pad.event_type == "signup").all()
    assert pad.account_id.is_unique and not pad.account_id.isin(world.account_id[world.typology == "legit"]).any()
    span = (pad.event_time.max() - pad.event_time.min()).total_seconds() / 3600.0
    assert span <= 72.0
    assert (world.is_fraud == (world.typology == "padded_signup")).all()
    # the simulator's usual blending lets some rows borrow honest sessions, so only a majority is empty-handed
    assert ((pad.device_id < 0) & (pad.ip_id < 0)).mean() > 0.5


def test_honest_sign_ups_keep_growing_and_some_never_return(world):
    honest = world[world.typology == "legit"]
    signups = honest[honest.event_type == "signup"]
    mid = signups.event_time.min() + (signups.event_time.max() - signups.event_time.min()) / 2
    assert (signups.event_time > mid).sum() > (signups.event_time <= mid).sum()  # organic growth
    seen = set(honest.account_id[honest.event_type == "login"])
    assert 0.2 < 1.0 - signups.account_id.isin(seen).mean() < 0.5  # dormancy, so "no login" alone is not the signal


# ---- signup_burst is point-in-time -----------------------------------------------------------
def test_burst_is_nan_on_logins_and_in_the_warm_up(world, burst):
    is_s = world.event_type == "signup"
    assert burst.loc[~is_s].isna().all().all()
    first = world.event_time.min() + pd.Timedelta(days=14)
    warm = is_s & (world.event_time < first)
    assert warm.any() and burst.loc[warm].isna().all().all()
    assert burst.loc[is_s & ~warm].notna().all().all()


def test_burst_ignores_row_order(world, burst):
    shuf = world.sample(frac=1.0, random_state=3)
    got = signup_burst(shuf).loc[world.index]
    pd.testing.assert_frame_equal(got, burst)


def test_burst_does_not_change_when_future_rows_change(world, burst):
    cut = world.event_time.min() + pd.Timedelta(days=200)
    early = world.event_time < cut
    rng = np.random.default_rng(5)
    alt = world.copy()
    late = ~early
    alt.loc[late, "event_type"] = rng.choice(["signup", "login"], late.sum())
    alt.loc[late, "event_time"] = cut + pd.to_timedelta(rng.random(late.sum()) * 100 * 86_400, unit="s")
    got = signup_burst(alt)
    pd.testing.assert_frame_equal(got.loc[early], burst.loc[early])


def test_burst_does_not_change_when_future_rows_are_appended(world, burst):
    extra = world.tail(500).copy()
    extra["event_time"] = world.event_time.max() + pd.to_timedelta(np.arange(1, 501) * 60, unit="s")
    extra["event_type"] = "signup"
    extra.index = pd.RangeIndex(len(world), len(world) + len(extra))
    got = signup_burst(pd.concat([world, extra]))
    pd.testing.assert_frame_equal(got.loc[world.index], burst)


def test_burst_matches_a_slow_reference_on_a_small_table(world):
    small = world.iloc[:4000].reset_index(drop=True)
    got = signup_burst(small, warmup_days=0.0)
    t = small.event_time.astype("int64").to_numpy() / 1e9
    sign = (small.event_type == "signup").to_numpy()
    w, b = 24 * 3600.0, 30 * 86_400.0
    for i in np.flatnonzero(sign)[::40]:
        prev = t[sign & (t < t[i])]
        cnt = float((prev >= t[i] - w).sum())
        base = float(((prev >= t[i] - b) & (prev < t[i] - w)).sum())
        ratio = (cnt + 1.0) / (base * w / (b - w) + 1.0)
        assert got.signup_cnt.iloc[i] == pytest.approx(cnt)
        assert got.signup_burst_ratio.iloc[i] == pytest.approx(ratio)


# ---- the detector ----------------------------------------------------------------------------
def _scores(world, burst, seed: int = 0):
    ratio = burst.signup_burst_ratio.fillna(0.0).to_numpy()
    rng = np.random.default_rng(seed)
    is_s = (world.event_type == "signup").to_numpy()
    rand_all = rng.random(len(world))  # seeded random score over every event: the base rate at the same budget
    rand_signups = np.where(is_s, rng.random(len(world)), -1.0)  # the same, spent on sign-ups only (never on logins)
    return ratio, rand_all, rand_signups


def _one_column_rules(world, seed: int = 0) -> dict[str, np.ndarray]:
    """Single observed-column flags, ties broken at random (a flag alone has no order inside the flagged rows)."""
    tie = np.random.default_rng(100 + seed).random(len(world)) * 1e-3
    no_device_ip = ((world.device_id < 0) & (world.ip_id < 0)).to_numpy()
    no_session = (world.session_sec == 0).to_numpy()
    return {"no device and no IP": no_device_ip + tie, "no session": no_session + tie}


@pytest.fixture(scope="module", params=[0, 1, 2], ids=lambda s: f"seed{s}")
def seeded(request):
    w = fraudkernel.make("customer_list_padding", seed=request.param, n_events=N, horizon_days=HORIZON)
    return request.param, w, signup_burst(w)


def test_burst_rule_beats_a_random_sample_and_the_best_one_column_rule(seeded):
    seed, world, burst = seeded
    y = world.is_fraud.to_numpy().astype(bool)
    ratio, rand_all, rand_signups = _scores(world, burst, seed)
    r_burst = recall_at_budget(y, ratio, BUDGET)
    r_rand = recall_at_budget(y, rand_all, BUDGET)
    r_rand_s = recall_at_budget(y, rand_signups, BUDGET)
    cols = _one_column_rules(world, seed)
    r_cols = {k: recall_at_budget(y, v, BUDGET) for k, v in cols.items()}
    r_best = max(r_cols.values())
    assert r_rand < 0.05  # about the budget share of the table (measured 0.006 to 0.012 over seeds 0 to 2)
    assert r_rand_s < 0.08  # measured 0.026 to 0.040: even spending every alert on sign-ups barely finds the batch
    assert r_burst > 0.6  # measured 0.753, 0.764, 0.763 at seeds 0, 1, 2
    assert r_burst > 10 * r_rand
    assert r_burst > 10 * r_rand_s
    # best single column measured 0.611 to 0.625; the burst leads it by 0.13 to 0.15
    assert r_burst > r_best + 0.05, (r_burst, r_cols)
    # why the columns look so good: honest rows never have them missing, so each flag is exact on the rows that kept it
    for name, flag in {
        "no device and no IP": cols["no device and no IP"] >= 1.0,
        "no session": cols["no session"] >= 1.0,
    }.items():
        assert y[flag].mean() > 0.99, name  # precision 1.00 by construction of the simulator (measured 1.00 on seeds 0 to 2)


def test_a_model_trained_before_the_batch_has_no_positive_example(world):
    cutoff = 0.7 * HORIZON * 86_400.0
    t = (world.event_time - world.event_time.min()).dt.total_seconds()
    assert world.is_fraud[t < cutoff].sum() == 0  # the batch starts at 0.80 of the horizon: first of its kind


# ---- the audit-date check --------------------------------------------------------------------
def test_flagged_window_is_mostly_dormant_against_a_control(world, burst):
    ratio, _, _ = _scores(world, burst)
    flagged = alert_mask(ratio, BUDGET)
    is_s = (world.event_type == "signup").to_numpy()
    window = existence_sample(world, 400, seed=1, rows=flagged & is_s)
    control = existence_sample(world, 400, seed=1, rows=~flagged & is_s)
    assert len(window) == 400 and len(control) == 400
    assert window.dormant.mean() > 0.7  # run at seed 0: 0.835
    assert control.dormant.mean() < 0.5  # run at seed 0: 0.34, the honest dormancy
    assert window.dormant.mean() - control.dormant.mean() > 0.3


def test_existence_sample_reads_later_events_so_no_detector_path_may_import_it():
    """It is an audit-date statistic. Only its own module may name it; no feature, detector, serve or bench code does."""
    me = SRC / "eval" / "audit_sample.py"
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if p != me and ("existence_sample" in p.read_text() or "audit_sample" in p.read_text())
    ]
    assert offenders == []
    import fraudkernel.eval as ev
    import fraudkernel.features as ft
    import fraudkernel.features.registry as reg

    assert not any(hasattr(m, "existence_sample") for m in (ev, ft, reg))
