"""lebichot_cl: the folder passes the contract, update strategies change only what they should, and the regret formula holds."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from fraudkernel import bench
from fraudkernel.bench.papers_check import _NAMESPACE, _import_detector, check_paper
from fraudkernel.detectors import BaseDetector, TrainView, build_views, registry
from fraudkernel.schema import Requirements

pytest.importorskip("torch")

PID = "lebichot_cl"
PAPER = Path(__file__).resolve().parents[3] / "research" / "papers" / PID


def _forget() -> None:
    try:
        registry.unregister(PID)
    except Exception:  # noqa: BLE001 - not registered yet is fine
        pass


@pytest.fixture()
def mod():
    _forget()
    module = _import_detector(PAPER, PID)
    yield module
    _forget()


@pytest.fixture(scope="module")
def views():
    task = bench.load("cnp_card_testing", 0, n_events=3000)
    return build_views(task, Requirements(features=True, labels=True), include_raw=True)


def _split(train: TrainView, frac: float = 0.75) -> tuple[TrainView, TrainView]:
    assert train.X is not None
    X = train.X
    n = len(train.events)
    head = np.arange(n) < int(frac * n)
    labels = np.asarray(train.labels)
    return (
        TrainView(train.events[head], labels[head], X[head], train.cutoff),
        TrainView(train.events[~head], labels[~head], X[~head], train.cutoff),
    )


def test_folder_passes_the_contract():
    _forget()
    rep = check_paper(PAPER, time_limit=600)
    _forget()
    failed = [(s.name, s.detail) for s in rep.steps if s.status == "fail"]
    assert rep.ok and not failed, failed


def test_frz_updates_only_the_last_layer(mod, views):
    head, late = _split(views[0])
    det = mod.Detector(strategy="frz", n_members=1, seed=0).fit(head)
    before = det.snapshot()
    det.update(late)
    after = det.snapshot()
    for b, a in zip(before, after, strict=True):
        for x, y in zip(b[:-2], a[:-2], strict=True):
            assert np.array_equal(x, y), "a frozen layer changed"
    assert any(not np.array_equal(x, y) for b, a in zip(before, after, strict=True) for x, y in zip(b[-2:], a[-2:], strict=True))


def test_batch_never_changes_the_weights(mod, views):
    head, late = _split(views[0])
    det = mod.Detector(strategy="batch", n_members=1, seed=0).fit(head)
    before = det.snapshot()
    det.update(late)
    after = det.snapshot()
    for b, a in zip(before, after, strict=True):
        for x, y in zip(b, a, strict=True):
            assert np.array_equal(x, y)


def test_regret_matches_eq5_on_a_hand_built_matrix(mod):
    drift = importlib.import_module(f"{_NAMESPACE}.{PID}.drift")
    m = np.array(
        [
            [0.5, 0.4, 0.2, 0.1],
            [0.0, 0.6, 0.3, 0.2],
            [0.0, 0.0, 0.7, 0.4],
            [0.0, 0.0, 0.0, 0.8],
        ]
    )
    expect = np.full((4, 4), np.nan)
    expect[0, 2] = (0.4 - 0.2) / 0.4  # ref = m[0, 1] = 0.4, Eq. 5 is -(m[a, b] - ref) / ref
    expect[0, 3] = (0.4 - 0.1) / 0.4
    expect[1, 3] = (0.3 - 0.2) / 0.3  # ref = m[1, 2] = 0.3
    np.testing.assert_allclose(drift.regret(m, [0, 1, 2, 3], gap=1), expect)


def test_save_and_load_give_the_same_scores(mod, views, tmp_path):
    head, _ = _split(views[0])
    det = mod.Detector(strategy="frze", n_members=2, seed=0).fit(head)
    det.save(tmp_path / "model")
    back = BaseDetector.load(tmp_path / "model")
    np.testing.assert_array_equal(det.score(views[1]), back.score(views[1]))


def test_retrain_update_after_load_matches_the_in_memory_detector(mod, views, tmp_path):
    head, late = _split(views[0])
    det = mod.Detector(strategy="retrain", n_members=1, seed=0, init_days=40, gap_days=0, epochs_init=2).fit(head)
    det.save(tmp_path / "model")
    back = BaseDetector.load(tmp_path / "model")
    det.update(late)
    back.update(late)
    for a, b in zip(det.snapshot(), back.snapshot(), strict=True):  # type: ignore[attr-defined]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(det.score(views[1]), back.score(views[1]))


def test_a_loaded_detector_scores_without_torch(mod, views, tmp_path):
    head, _ = _split(views[0])
    det = mod.Detector(strategy="frze", n_members=2, seed=0, epochs_init=1).fit(head)
    det.save(tmp_path / "model")
    code = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, sys.argv[4])
        sys.modules["torch"] = None  # any import of torch now raises ImportError
        import numpy as np
        import pandas as pd
        from pathlib import Path
        from fraudkernel.bench.papers_check import _import_detector
        from fraudkernel.detectors import BaseDetector
        _import_detector(Path(sys.argv[1]), sys.argv[2])
        det = BaseDetector.load(sys.argv[3])
        X = pd.DataFrame(np.zeros((3, len(det._columns))), columns=det._columns)
        s = det.score_with(det.snapshot(), X)
        assert s.shape == (3,) and np.isfinite(s).all()
        """
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code, str(PAPER), PID, str(tmp_path / "model"), str(PAPER.parents[2] / "src")],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-800:]


def test_late_label_share_counts_labels_absorbed_before_they_exist(mod):
    drift = importlib.import_module(f"{_NAMESPACE}.{PID}.drift")
    day_s = 86400.0
    day = np.array([0, 0, 0, 1, 5])
    y = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
    # gap 2: day 0 is absorbed at the start of day 2 (t = 2 * day_s)
    lt = np.array([1.5 * day_s, 3.0 * day_s, 0.5 * day_s, np.nan, 0.0])
    share = drift.late_label_share(day, lt, y, gap=2, t0=0.0, first_day=2, last_day=3)
    # fraud rows of days 0..1: arrival 1.5 (seen), 3.0 (late), NaN (never arrives: late); day 5 is outside the replay
    assert share == pytest.approx(2 / 3)
    assert np.isnan(drift.late_label_share(day, lt, y, gap=2, t0=0.0, first_day=9, last_day=10))
