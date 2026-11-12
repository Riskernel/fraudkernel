"""Round-3 persona fixes (run 4): stationary label feature, honest raw baseline, own-label leak, immature window."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudkernel import make
from fraudkernel.features import build_features
from fraudkernel.features.pit import KNOWN_FRAUD_WINDOW

DAY = 86400.0


@pytest.fixture(scope="module")
def world():
    return make("cnp_card_testing", seed=3, n_events=400_000)


def test_known_fraud_is_stationary_between_train_and_test(world):
    """Train and test means of the label feature are comparable once the first window of label history has filled.

    The world is 180 days long, so the 30 day window plus label lag is a long warm-up at this size; the comparison
    therefore uses the train rows after day 60. The old cumulative count (an unbounded window) fails the same check.
    """
    ts = pd.to_datetime(world["event_time"]).astype("int64").to_numpy() / 1e9
    d = (ts - ts.min()) / DAY
    cut = np.quantile(d, 0.6)
    steady_train, test = (d >= 60) & (d < cut), d >= cut

    def ratio(X: pd.DataFrame, c: str) -> float:
        return float(X.loc[test, c].mean() / X.loc[steady_train, c].mean())

    X = build_features(world)
    cols = [c for c in X.columns if c in ("account_id_known_fraud", "device_id_known_fraud", "ip_id_known_fraud")]
    assert len(cols) == 3
    for c in cols:
        assert 1 / 1.5 < ratio(X, c) < 1.5, f"{c} drifts: test/train mean ratio {ratio(X, c):.2f}"
    from fraudkernel.features import pit

    cumulative = pit._known_fraud.__defaults__
    try:
        pit._known_fraud.__defaults__ = (400 * DAY,)  # longer than the world: the old cumulative count
        Xold = build_features(world)
    finally:
        pit._known_fraud.__defaults__ = cumulative
    assert max(ratio(Xold, c) for c in cols) > 1.5, "the guard must be able to see the old drift"


def test_known_fraud_window_drops_old_labels_and_stays_strictly_before():
    t = np.array([0.0, 10 * DAY, 50 * DAY, 100 * DAY])
    df = pd.DataFrame(
        {
            "event_time": t,
            "amount": 1.0,
            "account_id": 1,
            "observed_label": [1.0, 0.0, 0.0, 0.0],
            "label_time": [5 * DAY, np.nan, np.nan, np.nan],
        }
    )
    X = build_features(df, entities=["account_id"], pair_features=False)
    k = X["account_id_known_fraud"].to_numpy()
    # label arrives at day 5: unseen at day 0, seen at day 10, outside the 30 day window by day 50
    assert k.tolist() == [0.0, 1.0, 0.0, 0.0] and KNOWN_FRAUD_WINDOW == 30 * DAY
    df2 = df.copy()
    df2["label_time"] = [10 * DAY, np.nan, np.nan, np.nan]  # arrives exactly at the second event: not yet known
    assert build_features(df2, entities=["account_id"], pair_features=False)["account_id_known_fraud"].iat[1] == 0.0


# ---- F3: the label stream must not hand a test row its own label ----------------------------------------------------


@pytest.fixture(scope="module")
def task():
    from fraudkernel import bench

    return bench.load("ato_payout_change", 0, n_events=120_000)


def test_plain_join_of_task_labels_onto_test_gives_no_labels(task):
    got = task.test["event_id"].map(task.labels.set_index("event_id")["label"])
    assert got.notna().sum() == 0
    assert len(task.labels) > 0 and (task.labels["label_time"].map(pd.Timestamp.timestamp) <= task.cutoff).all()
    # the full stream does hold test-row labels: that is the leak the helper guards
    assert task.test["event_id"].isin(task.label_stream["event_id"]).sum() > 0


def test_attach_labels_and_labels_before_apply_the_arrival_rule(task):
    assert task.attach_labels(task.test).isna().all()
    assert task.attach_labels(task.train).isna().all()
    late = task.label_stream[task.label_stream["label_time"].map(pd.Timestamp.timestamp) > task.cutoff]
    assert len(late) > 0 and not task.labels_before(task.cutoff)["event_id"].isin(late["event_id"]).any()
    assert len(task.labels_before(task.stream["event_time"].max())) <= len(task.label_stream)


def test_raw_only_model_ignores_engineered_columns_and_headline_reports_both(world):
    from fraudkernel.baselines import GradientBoosting, GradientBoostingRaw

    sub = world.iloc[:30_000]
    X = build_features(sub, include_raw=True)
    y = sub["is_fraud"].to_numpy()
    m = GradientBoostingRaw().fit(X, y)
    used = set(m._raw(X).columns)
    assert {"amount", "geo_km", "session_sec", "category", "legacy_score", "event_type_code", "counterparty_type_code"} <= used
    assert not any("_cnt_" in c or "known_fraud" in c or "n_prior" in c for c in used)
    assert len(used) < X.shape[1] and m.name != GradientBoosting.name
    assert m.score(X).shape == (len(X),)
    # the headline results carry both feature sets
    import json
    from pathlib import Path

    r = json.loads((Path(__file__).resolve().parents[1] / "results" / "results.json").read_text())
    assert r["headline_raw_model"] == "gradient_boosting_raw" and set(r["headline_raw"]) == set(r["headline"])


# ---- F2: gb_raw uses the real raw observable columns ---------------------------------------------------------------


def test_gb_raw_feature_list_has_the_real_raw_columns(task):
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "bench_reference.py"
    spec = importlib.util.spec_from_file_location("bench_reference", p)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    Xtr, Xte = mod.raw_design(task)
    assert list(Xtr.columns) == list(Xte.columns)
    cols = set(Xtr.columns)
    assert {"amount", "geo_km", "session_sec", "category", "legacy_score", "event_type_code", "counterparty_type_code"} <= cols
    assert any(c.startswith("rail_") for c in cols)
    assert not cols & {"account_id", "device_id", "ip_id", "counterparty_id", "referrer_id", "event_time", "event_id"}
    assert Xtr["event_type_code"].nunique() > 1 and (Xtr["event_type_code"] >= 0).all()
    assert len(Xtr) == len(task.train) and len(Xte) == len(task.test)


# ------------------------------------------------------------ drift guards on every benchmark feature column
DRIFT_BOUND = (0.5, 2.0)  # test mean over train mean; never widened globally, exceptions below are named

# column -> one-line reason it is not held to the ratio bound. Mirrored in docs/bench.md ("Drift guards").
RATIO_EXCEPTIONS = {
    "legacy_score": "mean near 0, so a ratio is undefined; a standardised mean gap is checked instead",
}


def _mean_ratio_failures(Xtr: pd.DataFrame, Xte: pd.DataFrame) -> dict[str, float]:
    """Columns whose test/train mean ratio is outside DRIFT_BOUND, ignoring the named exceptions.

    A column that is all-missing or all-zero on the train rows must be the same on the test rows (a family that does not
    exist in the scenario: ``referrer_id_*`` is all-missing in ``cnp_card_testing``, ``event_type_code`` is all zero);
    anything else there is drift.
    """
    bad: dict[str, float] = {}
    for c in Xtr.columns:
        if c in RATIO_EXCEPTIONS:
            continue
        mtr, mte = float(Xtr[c].mean()), float(Xte[c].mean())
        if np.isnan(mtr) or mtr == 0.0:
            if not (np.isnan(mte) if np.isnan(mtr) else mte == 0.0):
                bad[c] = float("inf")
            continue
        r = mte / mtr
        if not (DRIFT_BOUND[0] <= r <= DRIFT_BOUND[1]):
            bad[c] = r
    return bad


@pytest.fixture(scope="module")
def bench_frames():
    from fraudkernel import bench

    return bench.load("cnp_card_testing", 3, n_events=300_000).features(include_raw=True)


def test_every_benchmark_feature_column_is_stationary_between_train_and_test(bench_frames):
    """Every column of ``features(include_raw=True)``: train-window mean vs test-window mean within [0.5, 2].

    This is the guard the round-4 review asked for after ``n_prior`` and ``distinct_*`` were found drifting by about
    2.6x between the windows (cumulative counts). At 300,000 events no column other than the named exceptions fails.
    """
    Xtr, Xte = bench_frames
    assert Xtr.shape[1] > 50  # the whole frame, not a hand-picked subset
    assert _mean_ratio_failures(Xtr, Xte) == {}
    # legacy_score: mean near 0, so compare the gap with the spread
    gap = abs(float(Xte["legacy_score"].mean()) - float(Xtr["legacy_score"].mean())) / float(Xtr["legacy_score"].std())
    assert gap < 0.1, f"legacy_score mean gap {gap:.2f} standard deviations"


def test_the_drift_guard_can_see_cumulative_counts(bench_frames):
    """The ratio check fires on the old behaviour: cumulative counts grow roughly 2.6x between the windows."""
    Xtr, Xte = bench_frames
    # emulate the old unbounded window on a copy: scale test-window counts by the factor the review measured
    X2 = Xte.copy()
    X2["account_id_n_prior"] = X2["account_id_n_prior"] * 2.6
    assert "account_id_n_prior" in _mean_ratio_failures(Xtr, X2)


def test_adversarial_validation_auc_stays_below_the_pre_fix_value():
    """Train-versus-test AUC on the features of one 300,000-event world.

    Same size and seed as ``results/adversarial_validation.json``. The pre-fix code (cumulative counts) measured 0.989 at
    this size; the fixed code measures 0.893. The bound 0.95 sits between them: it is a regression guard against the
    drift returning, not a claim that the features are drift-free (0.893 is far from 0.5; see docs/bench.md).
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "adversarial_validation", Path(__file__).parents[1] / "scripts" / "adversarial_validation.py"
    )
    assert spec is not None and spec.loader is not None
    av = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(av)
    res = av.measure("cnp_card_testing", 3, 300_000)
    assert res["n_events"] == 300_000
    assert res["adversarial_auc"] < 0.95, f"train/test AUC {res['adversarial_auc']}: features carry world time again"


def test_bench_score_without_ci_keeps_the_point_estimates():
    """``ci=False`` only skips the bootstrap; every estimate equals the full call's."""
    import numpy as np

    from fraudkernel import bench

    task = bench.load("cnp_card_testing", 0, n_events=20_000)
    s = np.random.default_rng(0).random(len(task.test))
    full = bench.score("cnp_card_testing", 0, s, n_events=20_000)
    fast = bench.score("cnp_card_testing", 0, s, n_events=20_000, ci=False)
    for m in ("recall_at_budget", "dollar_recall", "pr_auc", "case_recall"):
        a, b = full[m]["estimate"], fast[m]["estimate"]
        assert (np.isnan(a) and np.isnan(b)) or a == b, m
        assert np.isnan(fast[m]["lo"]) and np.isnan(fast[m]["hi"])
    a, b = fast["dollars_stoppable"], full["dollars_stoppable"]
    assert (np.isnan(a) and np.isnan(b)) or a == b


# ------------------------------------------------ the drift guard on all four headline scenarios (wave 3c, Kaggle Fix 3)
# One seed of each scenario at 300,000 events (about 5 s each; at 100,000 the train window is mostly warm-up and fails for that
# reason). The mean-ratio bound [0.5, 2] stays the rule. A named family may instead pass on a robust statistic, or on a
# documented wider bound. Mirrored in docs/bench.md ("Drift guards").
SHORT_WINDOW_SUFFIXES = ("_cnt_1h", "_amt_1h", "_cnt_24h", "_amt_24h", "_cnt_7d", "_amt_7d")
KNOWN_FRAUD_BOUND = (0.5, 4.0)


def _robust_ratios(a: pd.Series, b: pd.Series) -> list[float]:
    """Test/train ratios of the 99th percentile and the 1%-per-tail trimmed mean; 0/0 counts as equal (1.0)."""
    from scipy.stats import trim_mean

    out = []
    for f in (lambda v: float(np.quantile(v, 0.99)), lambda v: float(trim_mean(v, 0.01))):
        x, y = f(a.dropna().to_numpy("float64")), f(b.dropna().to_numpy("float64"))
        out.append(1.0 if x == y == 0.0 else (float("inf") if x == 0.0 else y / x))
    return out


def _exception_kind(col: str, scenario: str) -> str | None:
    """Why a column may miss the mean-ratio bound, or None. Each kind is documented in docs/bench.md."""
    if col.endswith("_known_fraud"):
        return "known_fraud"  # counts of labels that arrived: a label-delay channel, not a burst
    if scenario == "promo_abuse" and col.startswith("referrer_id_"):
        return "referral_ring"  # a referrer's activity is one ring's campaign
    if col.endswith(SHORT_WINDOW_SUFFIXES):
        return "short_window"  # campaign bursts inside the train window
    return None


def _drift_failures(Xtr: pd.DataFrame, Xte: pd.DataFrame, scenario: str) -> dict[str, str]:
    bad: dict[str, str] = {}
    for c in Xtr.columns:
        if c in RATIO_EXCEPTIONS:
            continue
        r = _mean_ratio_failures(Xtr[[c]], Xte[[c]]).get(c)
        if r is None:
            continue
        kind = _exception_kind(c, scenario)
        if kind == "known_fraud" and KNOWN_FRAUD_BOUND[0] <= r <= KNOWN_FRAUD_BOUND[1]:
            continue
        if kind in ("short_window", "referral_ring") and r != float("inf"):
            rob = _robust_ratios(Xtr[c], Xte[c])
            if any(DRIFT_BOUND[0] <= x <= DRIFT_BOUND[1] for x in rob):
                continue
        bad[c] = f"mean ratio {r:.2f}, exception kind {kind}"
    return bad


@pytest.mark.parametrize("scenario", ["cnp_card_testing", "app_scam_mules", "ato_payout_change", "promo_abuse"])
def test_drift_guard_on_each_headline_scenario(scenario):
    from fraudkernel import bench

    Xtr, Xte = bench.load(scenario, 3, n_events=300_000).features(include_raw=True)
    assert _drift_failures(Xtr, Xte, scenario) == {}
    gap = abs(float(Xte["legacy_score"].mean()) - float(Xtr["legacy_score"].mean())) / float(Xtr["legacy_score"].std())
    assert gap < 0.1, f"{scenario}: legacy_score mean gap {gap:.2f} standard deviations"


def test_the_robust_statistic_catches_real_drift_in_a_short_window_column():
    """A short-window column passes on a burst (mean off, 99th percentile equal) and fails on a level shift."""
    rng = np.random.default_rng(0)
    base = pd.Series(rng.poisson(0.3, 5000).astype(float))
    burst = base.copy()
    burst.iloc[:40] = 300.0  # a campaign in the train window: the mean explodes, the 99th percentile does not
    assert DRIFT_BOUND[0] > _mean_ratio_failures(pd.DataFrame({"x_cnt_1h": burst}), pd.DataFrame({"x_cnt_1h": base}))["x_cnt_1h"]
    assert _drift_failures(pd.DataFrame({"x_cnt_1h": burst}), pd.DataFrame({"x_cnt_1h": base}), "cnp_card_testing") == {}
    shifted = base + 5.0  # a real shift: every statistic moves
    assert "x_cnt_1h" in _drift_failures(
        pd.DataFrame({"x_cnt_1h": base}), pd.DataFrame({"x_cnt_1h": shifted}), "cnp_card_testing"
    )
    # a column that is not a short window gets no robust-statistic pass
    assert "x_n_prior" in _drift_failures(
        pd.DataFrame({"x_n_prior": burst}), pd.DataFrame({"x_n_prior": base}), "cnp_card_testing"
    )
