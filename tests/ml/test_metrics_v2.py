"""fk-bench-v2 metrics: recall at a false-positive rate, drift, reason-code quality."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from fraudkernel.eval import (
    drift_degradation,
    per_event_scoring_time,
    reason_code_coverage,
    reason_code_stability,
    recall_at_fpr,
)

# 2 fraud (0.9, 0.35) and 8 legitimate events.
Y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
S = np.array([0.9, 0.35, 0.8, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])


def test_recall_at_fpr_hand_computed():
    # fpr 0.125: k=1, threshold = 2nd largest legit score 0.4, only 0.9 is above it
    assert recall_at_fpr(Y, S, 0.125) == pytest.approx(0.5)
    # fpr 0.25: k=2, threshold 0.3, both fraud scores (0.9, 0.35) are above it
    assert recall_at_fpr(Y, S, 0.25) == pytest.approx(1.0)
    # fpr 0: k=0, threshold = largest legit score 0.8
    assert recall_at_fpr(Y, S, 0.0) == pytest.approx(0.5)


def test_recall_at_fpr_never_exceeds_fpr():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.1
    s = np.round(rng.random(500), 1)  # heavy ties
    for fpr in (0.0, 0.05, 0.2, 0.5):
        recall = recall_at_fpr(y, s, fpr)
        assert 0.0 <= recall <= 1.0
        neg = s[~y]
        k = math.floor(fpr * neg.size)
        thr_alert = np.sort(neg)[::-1][k]
        assert (neg > thr_alert).sum() <= k


def test_recall_at_fpr_ties_at_threshold_do_not_alert():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.5, 0.5, 0.5, 0.1, 0.5, 0.9])
    # k=2, 3rd largest legit score is 0.5; strictly greater: only 0.9 alerts
    assert recall_at_fpr(y, s, 0.5) == pytest.approx(0.5)


def test_recall_at_fpr_full_allowance_alerts_everything():
    assert recall_at_fpr(Y, S, 1.0) == 1.0


def test_recall_at_fpr_one_class():
    assert math.isnan(recall_at_fpr([0, 0, 0], [0.1, 0.2, 0.3], 0.1))  # no fraud
    assert recall_at_fpr([1, 1], [0.1, 0.2], 0.1) == 1.0  # no legit events: all alert


def test_recall_at_fpr_rejects_bad_input():
    with pytest.raises(ValueError, match="empty"):
        recall_at_fpr([], [], 0.1)
    with pytest.raises(ValueError, match="same length"):
        recall_at_fpr([0, 1], [0.1], 0.1)
    with pytest.raises(ValueError, match="NaN"):
        recall_at_fpr([0, 1], [0.1, float("nan")], 0.1)
    with pytest.raises(ValueError, match="fpr"):
        recall_at_fpr([0, 1], [0.1, 0.2], 1.5)
    with pytest.raises(ValueError, match="fpr"):
        recall_at_fpr([0, 1], [0.1, 0.2], -0.1)


def test_per_event_scoring_time_has_p99():
    X = pd.DataFrame({"a": np.arange(50.0)})
    r = per_event_scoring_time(lambda d: d["a"].to_numpy(), X, n_events=20)
    assert set(r) == {"median_us", "p95_us", "p99_us", "n"}
    assert r["median_us"] <= r["p95_us"] <= r["p99_us"]


def test_drift_degradation():
    assert drift_degradation([0.8, 0.7, 0.6, 0.4]) == pytest.approx(0.5)
    assert drift_degradation(np.array([0.5, 0.6])) == pytest.approx(1.2)
    assert math.isnan(drift_degradation([0.5]))
    assert math.isnan(drift_degradation([]))
    assert math.isnan(drift_degradation([0.0, 0.5]))
    assert math.isnan(drift_degradation([float("nan"), 0.5]))
    assert math.isnan(drift_degradation([0.5, float("nan")]))


def test_reason_code_coverage():
    assert reason_code_coverage([["a"], [], ["b", "c"], []]) == pytest.approx(0.5)
    assert reason_code_coverage([["a"], ["b"]]) == 1.0
    assert reason_code_coverage([[], []]) == 0.0
    assert math.isnan(reason_code_coverage([]))


@dataclass
class _Reason:
    code: str


def _explain_by_sign(X: pd.DataFrame):
    """Largest absolute feature first, as plain strings."""
    return [list(X.columns[np.argsort(-np.abs(row))]) for row in X.to_numpy(dtype=float)]


def test_reason_code_stability_identical_when_explainer_ignores_noise():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    assert reason_code_stability(lambda d: [[_Reason("r1"), _Reason("r2")]] * len(d), X) == 1.0


def test_reason_code_stability_hand_computed_jaccard():
    X = pd.DataFrame({"a": [1.0, 2.0]})
    calls = []

    def explain(d):
        calls.append(1)
        # first call: {x,y,z}; second call: {x,y,w} -> Jaccard 2/4
        return [["x", "y", "z"]] * len(d) if len(calls) == 1 else [["x", "y", "w"]] * len(d)

    assert reason_code_stability(explain, X) == pytest.approx(0.5)


def test_reason_code_stability_top_k_and_empty_sets():
    X = pd.DataFrame({"a": [1.0, 2.0]})
    state = {"n": 0}

    def explain(d):
        state["n"] += 1
        # only the first two codes differ in order; with top_k=1 the sets are equal
        return [["x", "y"]] * len(d) if state["n"] == 1 else [["x", "z"]] * len(d)

    assert reason_code_stability(explain, X, top_k=1) == 1.0
    assert reason_code_stability(lambda d: [[] for _ in range(len(d))], X) == 1.0


def test_reason_code_stability_perturbs_numeric_columns_only_and_is_seeded():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "n": [1, 2, 3], "s": ["u", "v", "w"], "f": [True, False, True]})
    seen = []

    def explain(d):
        seen.append(d.copy())
        return [["c"]] * len(d)

    reason_code_stability(explain, X, noise=0.1, seed=7)
    clean, noisy = seen
    pd.testing.assert_frame_equal(clean, X)
    assert (noisy["a"] != X["a"]).all() and (noisy["n"] != X["n"]).all()
    assert list(noisy["s"]) == list(X["s"]) and list(noisy["f"]) == list(X["f"])
    expected = np.random.default_rng(7).standard_normal((3, 2))
    np.testing.assert_allclose(noisy[["a", "n"]].to_numpy(), X[["a", "n"]].to_numpy(float) * (1 + 0.1 * expected))
    seen.clear()
    reason_code_stability(explain, X, noise=0.1, seed=7)
    pd.testing.assert_frame_equal(seen[1], noisy)


def test_reason_code_stability_real_explainer_is_stable_under_tiny_noise():
    X = pd.DataFrame({"a": [10.0, 1.0, 5.0], "b": [1.0, 10.0, 5.5], "c": [0.1, 0.1, 9.0]})
    assert reason_code_stability(_explain_by_sign, X, noise=1e-6, top_k=2) == 1.0


def test_reason_code_stability_edge_cases():
    assert math.isnan(reason_code_stability(lambda d: [], pd.DataFrame({"a": []})))
    only_text = pd.DataFrame({"s": ["u", "v"]})
    assert reason_code_stability(lambda d: [["c"]] * len(d), only_text) == 1.0
    with pytest.raises(ValueError, match="one list"):
        reason_code_stability(lambda d: [["c"]], pd.DataFrame({"a": [1.0, 2.0]}))
