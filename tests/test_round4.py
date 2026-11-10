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
