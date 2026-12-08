"""Contract tests for the ggbm folder: path rows, point-in-time reads, weights, explanations, save and load, validation split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudkernel import bench
from fraudkernel.bench.papers_check import _import_detector
from fraudkernel.detectors import ScoreView, TrainView
from fraudkernel.detectors import registry as reg
from fraudkernel.detectors.base import BaseDetector
from fraudkernel.detectors.views import build_views
from fraudkernel.features.schema import to_seconds
from fraudkernel.graph import GraphIndex

FOLDER = Path(__file__).resolve().parents[3] / "research" / "papers" / "ggbm"


@pytest.fixture(scope="module")
def ggbm():
    try:
        reg.unregister("ggbm")
    except Exception:  # noqa: BLE001 - not registered yet is fine
        pass
    mod = _import_detector(FOLDER, "ggbm")
    yield mod
    try:
        reg.unregister("ggbm")
    except Exception:  # noqa: BLE001
        pass


@pytest.fixture(scope="module")
def views(ggbm):
    task = bench.load("cnp_card_testing", 0, n_events=3000)
    return build_views(task, ggbm.Detector.requires, include_raw=True)


def _frame(accounts, devices, days) -> pd.DataFrame:
    """A small event frame: one device link per event, no IP address, no counterparty."""
    n = len(accounts)
    return pd.DataFrame(
        {
            "event_id": np.arange(n, dtype="int64"),
            "account_id": np.asarray(accounts, dtype="int64"),
            "device_id": np.asarray(devices, dtype="int64"),
            "ip_id": np.full(n, -1, dtype="int64"),
            "counterparty_id": np.full(n, -1, dtype="int64"),
            "counterparty_type": "none",
            "amount": np.full(n, 10.0),
            "event_time": pd.Timestamp("2026-01-01") + pd.to_timedelta(np.asarray(days, dtype="float64"), unit="D"),
        }
    )


def test_one_row_scores_and_explains_without_rebuilding_the_index(views, ggbm, monkeypatch):
    tv, sv = views
    det = ggbm.Detector(n_rounds=40).fit(tv)

    def boom(self, *a, **k):
        raise AssertionError("a lone event must reuse the stored history, not rebuild a GraphIndex")

    monkeypatch.setattr(GraphIndex, "__init__", boom)
    one = ScoreView(sv.events.iloc[:1], sv.X.iloc[:1])
    s = det.score(one)
    assert s.shape == (1,) and np.isfinite(s).all()
    assert len(det.explain(one)) == 1


def test_fit_without_a_graph_view_builds_the_index_itself(views, ggbm):
    tv, sv = views
    bare = TrainView(tv.events, np.asarray(tv.labels), tv.X, tv.cutoff)  # graph=None
    det = ggbm.Detector(n_rounds=40).fit(bare)
    assert det.score(sv).shape == (len(sv.events),)


def test_path_weights_sum_to_one_per_event(views, ggbm):
    _, sv = views
    ps = ggbm.build_paths(sv.graph.index, sv.events, 3)
    sums = np.bincount(ps.event, weights=ps.weights, minlength=len(sv.events))
    np.testing.assert_allclose(sums, 1.0)


def test_own_account_is_not_its_own_second_hop(ggbm):
    # account 1 touches device 5 on days 0 and 1, account 2 on day 2. Each event: head, device hop; day 2 adds account 1.
    events = _frame([1, 1, 2], [5, 5, 5], [0.0, 1.0, 2.0])
    ps = ggbm.build_paths(GraphIndex(events), events, 3)
    assert ps.n_paths.tolist() == [2, 2, 3]


def test_rows_ignore_later_events(ggbm):
    base = _frame([1, 1, 2, 3], [5, 5, 5, 5], [0.0, 1.0, 2.0, 3.0])
    later = base.copy()
    later.loc[2:, "account_id"] = [9, 9]
    later.loc[2:, "device_id"] = [6, 5]
    scored = base.iloc[[1]]
    a = ggbm.build_paths(GraphIndex(base), scored, 3)
    b = ggbm.build_paths(GraphIndex(later), scored, 3)
    np.testing.assert_array_equal(a.graph, b.graph)
    np.testing.assert_array_equal(a.n_paths, b.n_paths)


def test_contributions_sum_to_the_weighted_raw_score(views, ggbm):
    tv, sv = views
    det = ggbm.Detector(n_rounds=40).fit(tv)
    ps, M = det._rows(sv.events, sv.X, det._history(sv))
    raw = det._booster.predict(M, raw_score=True)
    expected = np.bincount(ps.event, weights=ps.weights * raw, minlength=len(sv.events))
    got = det.contributions(sv).to_numpy().sum(axis=1)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_save_load_scores_identically(views, ggbm, tmp_path):
    tv, sv = views
    det = ggbm.Detector(n_rounds=40).fit(tv)
    one = ScoreView(sv.events.iloc[:5], sv.X.iloc[:5])
    before_full, before_one = det.score(sv), det.score(one)
    det.save(tmp_path / "m")
    again = BaseDetector.load(tmp_path / "m")
    np.testing.assert_array_equal(again.score(sv), before_full)
    np.testing.assert_array_equal(again.score(one), before_one)


def test_latest_events_mask_ignores_row_order_and_time_dtype(ggbm):
    t = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    expected = np.array([True, False, False, False, True])  # the latest 40 percent: times 4 and 5
    np.testing.assert_array_equal(ggbm._latest_events(t, 0.4), expected)
    perm = np.array([3, 0, 4, 1, 2])
    np.testing.assert_array_equal(ggbm._latest_events(t[perm], 0.4), expected[perm])
    dt = pd.Series(pd.to_datetime(t, unit="s"))
    np.testing.assert_array_equal(ggbm._latest_events(to_seconds(dt), 0.4), expected)
    assert not ggbm._latest_events(t, 0.0).any()


def test_single_class_training_set_scores_zero(views, ggbm):
    tv, sv = views
    zero = TrainView(tv.events, np.zeros(len(tv.events), dtype=int), tv.X, tv.cutoff, graph=tv.graph)
    det = ggbm.Detector(n_rounds=40).fit(zero)
    np.testing.assert_array_equal(det.score(sv), np.zeros(len(sv.events)))
