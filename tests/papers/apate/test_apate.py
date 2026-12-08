"""APATE (research/papers/apate): the RFM and exposure rules on small arrays, and the detector on one simulator world.

The folder is imported by path, as `fraudkernel papers check` does, so nothing needs installing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fraudkernel import bench
from fraudkernel.bench.papers_check import _import_detector
from fraudkernel.detectors import ScoreView, build_score_view, build_views
from fraudkernel.detectors.registry import unregister

FOLDER = Path(__file__).resolve().parents[3] / "research" / "papers" / "apate"
HOUR = 3_600_000
DAY = 24 * HOUR


@pytest.fixture(scope="module")
def mod():
    unregister("apate")  # the folder registers itself on import
    return _import_detector(FOLDER, "apate")


def _arrays(mod, account, counterparty, category, rail, t_ms, amount):
    n = len(account)
    return mod.EventArrays(
        account=np.asarray(account, dtype="int64"),
        counterparty=np.asarray(counterparty, dtype="int64"),
        category=np.asarray(category, dtype="int64"),
        rail=np.asarray(rail, dtype="int64"),
        t_ms=np.asarray(t_ms, dtype="int64"),
        amount=np.asarray(amount, dtype="float64"),
        geo_km=np.zeros(n),
    )


def _base():
    return dict(
        account=[0, 0, 0, 1, 0, 0],
        counterparty=[5, 5, 6, 5, 5, 5],
        category=[0, 0, 1, 0, 0, 0],
        rail=[0, 0, 0, 0, 0, 0],
        t_ms=[0, 10 * 60_000, 20 * 60_000, 30 * 60_000, 5 * HOUR, 2 * DAY],
        amount=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    )


def test_gamma_leaves_one_percent_at_the_window_edge(mod):
    for window in (1.0, 7.0, 30.0):
        assert np.exp(-mod.gamma_for_window(window) * window) == pytest.approx(0.01)


def test_rfm_counts_only_strictly_earlier_rows(mod):
    base = _base()
    ref = mod.RfmIndex(None).features(_arrays(mod, **base))
    # the last row's amount is not history for any row; only that row's own amount columns (amount, log amount) move
    later = dict(base, amount=[10.0, 20.0, 30.0, 40.0, 50.0, 9999.0])
    differs = ~np.isclose(mod.RfmIndex(None).features(_arrays(mod, **later)), ref, equal_nan=True)
    assert not differs[:5].any()
    assert differs[5].sum() <= 2
    # changing row 2 leaves rows 0 and 1 alone; row 2 moves only in its own amount columns
    changed = dict(base, amount=[10.0, 20.0, 9999.0, 40.0, 50.0, 60.0])
    differs = ~np.isclose(mod.RfmIndex(None).features(_arrays(mod, **changed)), ref, equal_nan=True)
    assert not differs[:2].any()
    assert differs[2].sum() <= 2


def test_exposure_mass_is_one_with_a_seed_and_zero_without(mod):
    account = np.array([0, 0, 1, 1], dtype="int64")
    cp = np.array([10, 11, 10, 12], dtype="int64")
    t = np.array([0, HOUR, 2 * HOUR, 3 * HOUR], dtype="int64")
    gamma = mod.gamma_for_window(7.0)
    seeded = np.array([0, -1, -1, -1], dtype="int64")  # only row 0 is a confirmed fraud, known from time 0
    snap = mod.build_snapshot(account, cp, t, seeded, 4 * HOUR, gamma)
    assert snap.n_seeds == 1
    assert snap.mass == pytest.approx(1.0, abs=1e-9)
    empty = mod.build_snapshot(account, cp, t, np.full(4, -1, dtype="int64"), 4 * HOUR, gamma)
    assert empty.n_seeds == 0
    assert empty.mass == 0.0


def test_one_transaction_splits_its_exposure_evenly_between_its_two_nodes(mod):
    gamma = mod.gamma_for_window(1.0)
    snap = mod.build_snapshot(
        np.array([0], dtype="int64"),
        np.array([10], dtype="int64"),
        np.array([0], dtype="int64"),
        np.array([0], dtype="int64"),
        HOUR,
        gamma,
    )
    assert snap.mass == pytest.approx(1.0, abs=1e-9)
    assert snap.xi_node.size == 2
    assert snap.xi_node[0] == pytest.approx(snap.xi_node[1])


def _stream_view(mod, task, rows=None):
    """A score view over the given rows of the test frame (default all), answered from the whole stream, as the harness does."""
    test = task.test if rows is None else task.test.iloc[rows]
    return build_score_view(test, mod.Detector.requires, X=None, history=task.stream)


@pytest.fixture(scope="module")
def world(mod):
    task = bench.load("cnp_card_testing", 0, n_events=20_000)
    train, score = build_views(task, mod.Detector.requires, include_raw=True, use_labels=True)
    det = mod.Detector(seed=0).fit(train)
    return det, task, score


def test_the_score_view_universe_is_the_whole_stream(world):
    _, task, score = world
    assert score.graph is not None
    assert len(score.graph.index.events) == len(task.stream)
    assert len(task.stream) > len(task.test)  # the scored batch is a part of the stream, not all of it


def test_scores_do_not_depend_on_which_other_rows_are_in_the_batch(mod, world):
    det, task, score = world
    full = det.score(score)
    n = len(task.test)
    for rows in (np.arange(n - 200, n), np.arange(0, n, 7), np.array([3])):
        sub = det.score(_stream_view(mod, task, rows))
        np.testing.assert_allclose(sub, full[rows], rtol=1e-12, atol=1e-12)


def test_test_rows_count_every_earlier_stream_event_not_only_the_scored_batch(mod, world):
    det, task, score = world
    col = mod.feature_names().index("GlobalFrequencyWeek")
    arr = mod._arrays(score.events)
    feats = det._rfm_matrix(score, arr)
    stream = task.stream
    t_s = stream["event_time"].to_numpy(dtype="datetime64[ns]").astype("int64") // 1_000_000
    acc_s = stream["account_id"].to_numpy(dtype="int64")
    rng = np.random.default_rng(0)
    extra = 0
    for i in rng.choice(len(score.events), size=300, replace=False):
        t_i = int(arr.t_ms[i])
        want = int(((acc_s == arr.account[i]) & (t_s < t_i) & (t_s >= t_i - 7 * DAY)).sum())
        assert feats[i, col] == want
        in_batch = int(((arr.account == arr.account[i]) & (arr.t_ms < t_i) & (arr.t_ms >= t_i - 7 * DAY)).sum())
        extra += want > in_batch
    assert extra > 0  # the check can tell a full-stream count from a batch-only count


def test_a_one_row_view_with_the_stream_scores_like_the_batch(mod, world):
    det, task, score = world
    full = det.score(score)
    n = len(task.test)
    for i in (0, 17, n // 2, n - 1):
        one = det.score(_stream_view(mod, task, np.array([i])))
        assert one[0] == pytest.approx(full[i], rel=1e-12, abs=1e-12)


def test_without_a_graph_a_batch_sees_the_history_and_itself(mod, world):
    det, task, score = world
    rows = np.arange(len(task.test) - 300, len(task.test))
    test = task.test.iloc[rows]
    bare = det.score(ScoreView(events=score.events.iloc[rows].reset_index(drop=True), X=None))
    own = det.score(build_score_view(test, mod.Detector.requires, X=None, history=test))  # the stream is the batch alone
    np.testing.assert_allclose(bare, own, rtol=1e-12, atol=1e-12)


def test_a_nan_amount_does_not_poison_other_accounts(mod):
    base = _base()
    clean = mod.RfmIndex(None).features(_arrays(mod, **base))
    dirty = mod.RfmIndex(None).features(_arrays(mod, **dict(base, amount=[10.0, 20.0, 30.0, float("nan"), 50.0, 60.0])))
    cols = [i for i, n in enumerate(mod.feature_names()) if "Amount" in n and n not in ("Amount", "LogAmount")]
    # row 3 is the only event of account 1; rows 4 and 5 (account 0) never had it in a window
    np.testing.assert_allclose(dirty[4:6][:, cols], clean[4:6][:, cols], equal_nan=True)


def test_every_network_column_the_head_trains_on_has_live_rows(world):
    det, _, _ = world
    share = det.network_live_share
    net = [n for n in det.feature_names if n.startswith(("ST_", "MT_", "LT_"))]
    assert net  # the 30-day window is longer than the 7-day assumed label lag
    assert sorted(share) == sorted(net)
    assert all(v > 0.0 for v in share.values()), share


def test_windows_not_longer_than_the_label_lag_are_not_features(mod):
    det = mod.Detector(label_lag_days=7.0)
    assert [n for n in det.feature_names if n.startswith(("ST_", "MT_"))] == []
    assert [n for n in det.feature_names if n.startswith("LT_")] == ["LT_CCHScore", "LT_MCScore", "LT_TXScore"]
    short = mod.Detector(label_lag_days=0.5)
    assert any(n.startswith("ST_") for n in short.feature_names)
    with pytest.raises(ValueError):
        mod.Detector(label_lag_days=60.0)  # no window is longer than the lag: the network part would be empty


def test_the_cutoff_snapshot_seeds_only_from_events_at_least_one_lag_old(world):
    det, _, _ = world
    lag_ms = int(det.label_lag_days * DAY)
    hist = det._hist
    fraud = det._hist_y == 1
    old = hist.t_ms + lag_ms <= det._cutoff_ms
    in_window = hist.t_ms >= det._cutoff_ms - int(det.windows_days[-1] * DAY)
    assert det._frozen[-1].n_seeds == int((fraud & old & in_window).sum())


def test_later_stream_events_do_not_change_earlier_scores(mod, world):
    """Cutting the stream after the scored rows leaves their scores as they are: a row reads only strictly earlier events."""
    det, task, _ = world
    stream, test = task.stream, task.test
    cut = test["event_time"].quantile(0.5)
    rows = np.flatnonzero((test["event_time"] <= cut).to_numpy())
    short = stream[stream["event_time"] <= cut]
    assert 0 < len(short) < len(stream) and rows.size > 0  # later events exist, and are the ones dropped
    full = det.score(_stream_view(mod, task, rows))
    cutoff_view = build_score_view(test.iloc[rows], mod.Detector.requires, X=None, history=short)
    assert len(cutoff_view.graph.index.events) == len(short)
    np.testing.assert_allclose(det.score(cutoff_view), full, rtol=1e-12, atol=1e-12)


def test_window_sums_do_not_depend_on_other_groups_or_later_events(mod):
    """Window amount totals are bit-identical whatever other accounts or later events sit in the stream."""
    rng = np.random.default_rng(3)
    n = 400
    acc = rng.integers(0, 6, n)
    t = np.sort(rng.integers(0, 3 * DAY, n)) + 10_000
    amt = np.round(rng.lognormal(3.0, 2.0, n), 2)
    zeros = np.zeros(n, dtype="int64")
    full = _arrays(mod, acc, zeros, zeros, zeros, t, amt)
    keep = np.flatnonzero((acc != 5) & (t <= 2 * DAY))  # drop one whole account and everything after day two
    short = full.take(keep)
    rows = np.flatnonzero(t <= 2 * DAY)
    probe = full.take(rows)
    a = mod.RfmIndex(full).features(probe, include_batch=False)
    b = mod.RfmIndex(short).features(probe, include_batch=False)
    mine = np.isin(rows, keep)
    np.testing.assert_array_equal(a[mine], b[mine])


def test_the_score_view_stream_holds_no_truth_or_label_columns(world):
    from fraudkernel.columns import LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS

    _, task, score = world
    seen = set(score.graph.index.events.columns) | set(score.events.columns)
    assert not seen & (set(TRUTH_COLUMNS) | set(LABEL_PROCESS_COLUMNS))
    assert seen & set(task.stream.columns) == seen  # nothing the stream frame lacks
