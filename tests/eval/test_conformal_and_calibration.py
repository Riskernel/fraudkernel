"""Tests for MaturityCalibrator, estimate_maturity_share, and ConformalRiskController (split & Mondrian)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from fraudkernel.eval import (
    ConformalRiskController,
    MaturityCalibrator,
    estimate_maturity_share,
    expected_calibration_error,
)

DAY = 86_400.0


def test_estimate_maturity_share_recovers_delay_fraction():
    rng = np.random.default_rng(7)
    n = 4_000
    t = rng.uniform(0.0, 60.0 * DAY, n)
    cutoff = 60.0 * DAY
    y_true = (rng.random(n) < 0.05).astype(int)
    # Every fraud takes exactly 30 days to be reported: oldest 30 days arrive, newest 30 days do not.
    lt = np.where(y_true == 1, t + 30.0 * DAY, np.nan)
    y_obs = ((y_true == 1) & (lt <= cutoff)).astype(int)

    share = estimate_maturity_share(t, lt, y_obs, cutoff)
    assert 0.42 <= share <= 0.58

    # Zero-delay labels should yield maturity ~ 1.0.
    lt_fast = np.where(y_true == 1, t + 0.01 * DAY, np.nan)
    assert estimate_maturity_share(t, lt_fast, y_true, cutoff) == pytest.approx(1.0, abs=0.02)

    # Too few observed frauds safely falls back to 1.0.
    assert estimate_maturity_share(t[:20], np.full(20, np.nan), np.zeros(20, dtype=int), cutoff) == 1.0


def test_estimate_maturity_share_validation():
    with pytest.raises(ValueError, match="reference_frac"):
        estimate_maturity_share([0.0], [1.0], [1], 10.0, reference_frac=0.0)
    with pytest.raises(ValueError, match="min_maturity"):
        estimate_maturity_share([0.0], [1.0], [1], 10.0, min_maturity=2.0)
    with pytest.raises(ValueError, match="same length"):
        estimate_maturity_share([0.0, 1.0], [1.0], [1, 0], 10.0)
    with pytest.raises(ValueError, match="finite"):
        estimate_maturity_share([0.0], [1.0], [1], float("nan"))
    assert estimate_maturity_share([100.0], [110.0], [1], 50.0) == 1.0


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_maturity_calibrator_improves_ece_under_delayed_labels_and_roundtrips_json(method, tmp_path):
    rng = np.random.default_rng(42)
    n = 6_000
    raw = rng.normal(0.0, 1.5, n)
    p_true = 1.0 / (1.0 + np.exp(-(raw - 2.0)))
    y_true = (rng.random(n) < p_true).astype(int)

    # Simulate 50% missing fraud labels in calibration split due to chargeback lag.
    cal_n = 3_000
    arrived = rng.random(cal_n) < 0.5
    y_cal_obs = np.where(arrived, y_true[:cal_n], 0)

    naive = MaturityCalibrator(method=method).fit(raw[:cal_n], y_cal_obs)
    adjusted = MaturityCalibrator(method=method).fit(raw[:cal_n], y_cal_obs, maturity_share=0.5)

    p_naive = naive.predict_proba(raw[cal_n:])
    p_adj = adjusted.predict_proba(raw[cal_n:])
    assert np.all((p_adj >= 0.0) & (p_adj <= 1.0))

    ece_naive = expected_calibration_error(y_true[cal_n:], p_naive, n_bins=10)
    ece_adj = expected_calibration_error(y_true[cal_n:], p_adj, n_bins=10)
    assert ece_adj < ece_naive

    # Monotonicity check.
    grid = np.linspace(-4.0, 4.0, 50)
    assert np.all(np.diff(adjusted.predict_proba(grid)) >= -1e-12)

    # Plain JSON round-trip (no pickle).
    out = adjusted.save(tmp_path / f"cal_{method}.json")
    raw_json = json.loads(out.read_text(encoding="utf-8"))
    assert raw_json["format"] == 1 and raw_json["method"] == method
    reloaded = MaturityCalibrator.load(out)
    np.testing.assert_allclose(reloaded.predict_proba(raw[cal_n:]), p_adj, rtol=0.0, atol=1e-12)


def test_maturity_calibrator_auto_time_and_edge_cases():
    rng = np.random.default_rng(3)
    n = 2_000
    t = rng.uniform(0.0, 60.0 * DAY, n)
    cutoff = 60.0 * DAY
    y_true = (rng.random(n) < 0.05).astype(int)
    s = np.where(y_true == 1, rng.normal(2.0, 0.8, n), rng.normal(0.0, 0.8, n))
    lt = np.where(y_true == 1, t + 25.0 * DAY, np.nan)
    y_obs = ((y_true == 1) & (lt <= cutoff)).astype(int)

    cal = MaturityCalibrator("platt").fit(s, y_obs, event_time=t, label_time=lt, cutoff=cutoff)
    assert 0.35 <= cal.maturity_share <= 0.75

    # Single-class constant fallback.
    c0 = MaturityCalibrator("isotonic").fit(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0]))
    np.testing.assert_allclose(c0.predict_proba([0.0, 1.0]), [0.0, 0.0])
    reloaded = MaturityCalibrator.from_dict(c0.to_dict())
    np.testing.assert_allclose(reloaded.predict_proba([0.0, 1.0]), [0.0, 0.0])

    # Validation errors.
    with pytest.raises(ValueError, match="method"):
        MaturityCalibrator("beta")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_maturity"):
        MaturityCalibrator(min_maturity=0.0)
    with pytest.raises(RuntimeError, match="call fit"):
        MaturityCalibrator().predict_proba([0.5])
    with pytest.raises(RuntimeError, match="call fit"):
        MaturityCalibrator().to_dict()
    with pytest.raises(ValueError, match="maturity_share"):
        MaturityCalibrator().fit([0.1, 0.9], [0, 1], maturity_share=0.01)
    with pytest.raises(ValueError, match="finite"):
        cal.predict_proba([float("nan")])
    with pytest.raises(ValueError, match="format"):
        MaturityCalibrator.from_dict({"format": 99})


def test_conformal_controller_split_fpr_guarantee_and_triage():
    rng = np.random.default_rng(11)
    n_cal, n_test = 4_000, 4_000
    y_cal = (rng.random(n_cal) < 0.04).astype(int)
    s_cal = np.where(y_cal == 1, rng.normal(3.0, 0.8, n_cal), rng.normal(0.0, 1.0, n_cal))
    y_te = (rng.random(n_test) < 0.04).astype(int)
    s_te = np.where(y_te == 1, rng.normal(3.0, 0.8, n_test), rng.normal(0.0, 1.0, n_test))

    ctrl = ConformalRiskController(alpha_decline=0.005, alpha_review=0.02, alpha_step_up=0.08).fit(s_cal, y_cal)
    sm = ctrl.summary()
    assert sm.decline_threshold >= sm.review_threshold >= sm.step_up_threshold

    triage = ctrl.triage(s_te)
    neg = y_te == 0
    pos = y_te == 1
    fpr_decline = float(np.mean(triage[neg] == "decline"))
    fpr_review_or_decline = float(np.mean(np.isin(triage[neg], ["decline", "review"])))
    fpr_any = float(np.mean(triage[neg] != "approve"))

    # Exchangeable finite-sample FPR stays near or below target alphas.
    assert fpr_decline <= 0.012
    assert fpr_review_or_decline <= 0.032
    assert fpr_any <= 0.10
    # Fraud recall at decline/review is strong.
    assert float(np.mean(np.isin(triage[pos], ["decline", "review"]))) > 0.65

    # Prediction sets include ambiguous cases around the decision boundary.
    ps = ctrl.prediction_sets(s_te, alpha_legit=0.02, alpha_fraud=0.05)
    assert set(ps.columns) == {"p_legit", "p_fraud", "include_legit", "include_fraud", "set_size", "ambiguous"}
    assert ps["set_size"].isin([0, 1, 2]).all()
    assert ps["ambiguous"].any()

    # Plain JSON round-trip.
    reloaded = ConformalRiskController.from_dict(json.loads(json.dumps(ctrl.to_dict())))
    np.testing.assert_array_equal(reloaded.triage(s_te), triage)
    np.testing.assert_allclose(reloaded.p_legit(s_te), ctrl.p_legit(s_te))
    np.testing.assert_allclose(reloaded.p_fraud(s_te), ctrl.p_fraud(s_te))


def test_conformal_controller_mondrian_controls_group_fpr():
    rng = np.random.default_rng(19)
    n_g = 2_500
    # Group A has higher baseline scores than Group B on legitimate events.
    s_a_cal = rng.normal(2.0, 1.0, n_g)
    s_b_cal = rng.normal(0.0, 1.0, n_g)
    s_cal = np.concatenate([s_a_cal, s_b_cal])
    y_cal = np.zeros(2 * n_g, dtype=int)
    g_cal = np.array(["wire"] * n_g + ["card"] * n_g)

    s_a_te = rng.normal(2.0, 1.0, n_g)
    s_b_te = rng.normal(0.0, 1.0, n_g)
    s_te = np.concatenate([s_a_te, s_b_te])
    g_te = np.array(["wire"] * n_g + ["card"] * n_g)

    global_ctrl = ConformalRiskController(alpha_decline=0.01, alpha_review=0.03, alpha_step_up=0.08).fit(s_cal, y_cal)
    mondrian = ConformalRiskController(alpha_decline=0.01, alpha_review=0.03, alpha_step_up=0.08, min_group_size=100).fit(
        s_cal, y_cal, groups=g_cal
    )
    assert mondrian.groups == ("card", "wire")
    assert mondrian.summary("wire").decline_threshold > mondrian.summary("card").decline_threshold

    t_glob = global_ctrl.triage(s_te)
    t_mond = mondrian.triage(s_te, groups=g_te)

    # Global calibration over-alerts wire; Mondrian brings wire FPR back near alpha_review=0.03.
    wire_glob_fpr = float(np.mean(np.isin(t_glob[:n_g], ["decline", "review"])))
    wire_mond_fpr = float(np.mean(np.isin(t_mond[:n_g], ["decline", "review"])))
    card_mond_fpr = float(np.mean(np.isin(t_mond[n_g:], ["decline", "review"])))
    assert wire_glob_fpr > 0.045
    assert wire_mond_fpr <= 0.045
    assert card_mond_fpr <= 0.045

    # Unseen group falls back cleanly to global calibration.
    assert mondrian.summary("ach").n_legit == 2 * n_g
    assert mondrian.triage(np.array([0.0, 10.0]), groups=np.array(["ach", "ach"])).tolist() == ["approve", "decline"]

    # Mondrian with >= min_group_size positives in both groups activates group-conditional p_fraud;
    # sparse groups (< min_group_size positives) fall back to global _global_pos (P1-FK3a).
    y_cal_mix = np.zeros(2 * n_g, dtype=int)
    y_cal_mix[:120] = 1
    y_cal_mix[n_g : n_g + 120] = 1
    s_cal_mix = s_cal.copy()
    s_cal_mix[y_cal_mix == 1] += 3.0
    m2 = ConformalRiskController(alpha_decline=0.01, alpha_review=0.03, alpha_step_up=0.08, min_group_size=100).fit(
        s_cal_mix, y_cal_mix, groups=g_cal
    )
    assert set(m2._group_pos) == {"wire", "card"}
    pf = m2.p_fraud(np.array([5.5, 0.0, 4.0]), groups=np.array(["wire", "card", "ach"]))
    assert pf.shape == (3,) and pf[0] > pf[1]

    y_sparse_pos = np.zeros(2 * n_g, dtype=int)
    y_sparse_pos[:120] = 1  # wire has >= 100 positives
    y_sparse_pos[n_g : n_g + 3] = 1  # card has only 3 positives (< min_group_size)
    m_sparse = ConformalRiskController(alpha_decline=0.01, alpha_review=0.03, alpha_step_up=0.08, min_group_size=100).fit(
        s_cal_mix, y_sparse_pos, groups=g_cal
    )
    assert "wire" in m_sparse._group_pos and "card" not in m_sparse._group_pos
    np.testing.assert_allclose(
        m_sparse.p_fraud(np.array([4.0]), groups=np.array(["card"])),
        m_sparse.p_fraud(np.array([4.0])),
    )
    with pytest.raises(ValueError, match="same length"):
        m2.p_legit(np.array([0.1, 0.2]), groups=np.array(["wire"]))
    with pytest.raises(ValueError, match="same length"):
        m2.p_fraud(np.array([0.1, 0.2]), groups=np.array(["wire"]))
    with pytest.raises(ValueError, match="finite"):
        m2.p_legit(np.array([float("nan")]))
    with pytest.raises(ValueError, match="finite"):
        m2.p_fraud(np.array([float("nan")]))


def test_conformal_controller_small_sample_and_errors():
    # Too few legitimate rows for alpha=0.001 yields +inf fail-safe decline threshold.
    ctrl = ConformalRiskController(alpha_decline=0.001, alpha_review=0.05, alpha_step_up=0.2).fit(
        np.linspace(0.0, 1.0, 50), np.zeros(50, dtype=int)
    )
    assert math.isinf(ctrl.summary().decline_threshold)
    assert (ctrl.triage(np.array([0.5, 100.0])) != "decline").all()
    # With zero fraud rows in cal, p_fraud conservatively returns 1.0.
    np.testing.assert_allclose(ctrl.p_fraud([0.1, 0.9]), [1.0, 1.0])

    with pytest.raises(ValueError, match="alphas"):
        ConformalRiskController(alpha_decline=0.05, alpha_review=0.01, alpha_step_up=0.1)
    with pytest.raises(ValueError, match="min_group_size"):
        ConformalRiskController(min_group_size=0)
    with pytest.raises(ValueError, match="legitimate"):
        ConformalRiskController().fit([0.5, 0.9], [1, 1])
    with pytest.raises(ValueError, match="same length"):
        ConformalRiskController().fit([0.1, 0.2], [0, 0], groups=["a"])
    with pytest.raises(RuntimeError, match="call fit"):
        ConformalRiskController().triage([0.5])
    with pytest.raises(ValueError, match="alpha_legit"):
        ctrl.prediction_sets([0.5], alpha_legit=1.5)
    with pytest.raises(ValueError, match="format"):
        ConformalRiskController.from_dict({"format": 2})


def test_maturity_calibrator_cutoff_filtering_and_from_dict_validation():
    """P1-FK3b & P1-FK3c regressions: strict pre-cutoff fitting and deserialization guards."""
    rng = np.random.default_rng(99)
    n_pre, n_post = 400, 400
    t_pre = rng.uniform(0.0, 30.0 * DAY, n_pre)
    t_post = rng.uniform(30.0 * DAY, 60.0 * DAY, n_post)
    cutoff = 30.0 * DAY
    s_pre = rng.normal(0.0, 1.0, n_pre)
    y_pre = (s_pre > 1.5).astype(int)
    lt_pre = np.where(y_pre == 1, t_pre + 1.0 * DAY, np.nan)
    y_pre_obs = ((y_pre == 1) & (lt_pre <= cutoff)).astype(int)

    # Post-cutoff rows have inverted labels: if not filtered out, calibration would flip or shift sharply.
    s_post = rng.normal(0.0, 1.0, n_post)
    y_post = (s_post < -0.5).astype(int)
    lt_post = np.where(y_post == 1, t_post + 1.0 * DAY, np.nan)

    cal_only_pre = MaturityCalibrator("platt").fit(s_pre, y_pre_obs, event_time=t_pre, label_time=lt_pre, cutoff=cutoff)
    cal_with_post = MaturityCalibrator("platt").fit(
        np.concatenate([s_pre, s_post]),
        np.concatenate([y_pre_obs, y_post]),
        event_time=np.concatenate([t_pre, t_post]),
        label_time=np.concatenate([lt_pre, lt_post]),
        cutoff=cutoff,
    )
    grid = np.linspace(-2.0, 3.0, 20)
    np.testing.assert_allclose(cal_with_post.predict_proba(grid), cal_only_pre.predict_proba(grid), atol=1e-12)

    with pytest.raises(ValueError, match="strictly before cutoff"):
        MaturityCalibrator("platt").fit(s_post, y_post, event_time=t_post, label_time=lt_post, cutoff=cutoff)

    # Deserialization validation for MaturityCalibrator
    valid_cal = cal_only_pre.to_dict()
    for bad in (
        {**valid_cal, "maturity_share": 0.0},
        {**valid_cal, "maturity_share": -0.5},
        {**valid_cal, "maturity_share": float("nan")},
        {**valid_cal, "coef": float("inf")},
        {**valid_cal, "constant": 1.5},
        {**valid_cal, "method": "isotonic", "x_thresholds": [0.9, 0.1], "y_thresholds": [0.1, 0.9]},
        {**valid_cal, "method": "isotonic", "x_thresholds": [0.1, 0.9], "y_thresholds": [0.1, 1.5]},
        {**valid_cal, "method": "isotonic", "x_thresholds": [0.1], "y_thresholds": None},
        {**valid_cal, "method": "isotonic", "x_thresholds": None, "y_thresholds": None, "constant": None},
    ):
        with pytest.raises(ValueError):
            MaturityCalibrator.from_dict(bad)

    # Deserialization validation for ConformalRiskController
    ctrl = ConformalRiskController().fit(np.linspace(0.0, 1.0, 100), np.zeros(100, dtype=int))
    valid_ctrl = ctrl.to_dict()
    for bad_ctrl in (
        {**valid_ctrl, "global_neg": []},
        {**valid_ctrl, "global_neg": [0.5, 0.2]},
        {**valid_ctrl, "global_neg": [0.1, float("nan")]},
        {**valid_ctrl, "global_pos": [0.2, 0.1]},
        {**valid_ctrl, "group_neg": {"wire": [0.8, 0.3]}},
        {**valid_ctrl, "group_neg": "not_a_dict"},
    ):
        with pytest.raises(ValueError):
            ConformalRiskController.from_dict(bad_ctrl)
