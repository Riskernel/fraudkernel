"""Folder tests for the catchm paper detector: DeepWalk, the graph, Algorithm 1 and the detector contract."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudkernel.detectors import ScoreView, TrainView

_FOLDER = Path(__file__).resolve().parents[3] / "research" / "papers" / "catchm"


def _load(name: str):
    """Import a module of the folder under a private package name so the tests do not need an install."""
    pkg = "_catchm_under_test"
    if pkg not in sys.modules:
        spec = importlib.util.spec_from_file_location(pkg, _FOLDER / "pooling.py", submodule_search_locations=[str(_FOLDER)])
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        mod.__path__ = [str(_FOLDER)]  # type: ignore[attr-defined]
        sys.modules[pkg] = mod
    return importlib.import_module(f"{pkg}.{name}")


@pytest.fixture(scope="module")
def mods():
    # detector.py registers "catchm"; drop a stale registration so a second import in one session cannot clash.
    from fraudkernel.detectors import registry as reg

    reg.unregister("catchm")
    for key in [k for k in sys.modules if k.startswith("_catchm_under_test")]:
        del sys.modules[key]
    yield {n: _load(n) for n in ("deepwalk", "pooling", "detector")}
    reg.unregister("catchm")


def _events(rows: list[tuple[int, int, int, float]]) -> pd.DataFrame:
    """rows: (account, counterparty, event_id, time)."""
    a, c, e, t = zip(*rows, strict=True)
    return pd.DataFrame({"event_id": list(e), "event_time": list(t), "account_id": list(a), "counterparty_id": list(c)})


# -- DeepWalk ----------------------------------------------------------------------------------------------------------------


def test_walks_follow_edges_and_start_where_asked(mods):
    dw = mods["deepwalk"]
    indptr, indices = dw.build_csr(4, np.array([0, 1, 2]), np.array([1, 2, 3]))  # a path 0-1-2-3
    walks = dw.random_walks(indptr, indices, np.array([0, 3, 1]), 12, np.random.default_rng(0))
    assert walks.shape == (3, 12)
    assert list(walks[:, 0]) == [0, 3, 1]
    assert (np.abs(np.diff(walks.astype(int), axis=1)) == 1).all()  # every step moves along an edge of the path


def test_deepwalk_is_deterministic_and_separates_two_components(mods):
    dw = mods["deepwalk"]
    # two 6-cliques with no edge between them
    src, dst = [], []
    for base in (0, 6):
        for i in range(6):
            for j in range(i + 1, 6):
                src.append(base + i)
                dst.append(base + j)
    indptr, indices = dw.build_csr(12, np.array(src), np.array(dst))
    kw = {"walks_per_node": 100, "walk_length": 10, "dim": 8, "window": 3, "seed": 3, "batch": 64}
    e1 = dw.deepwalk(indptr, indices, **kw)
    e2 = dw.deepwalk(indptr, indices, **kw)
    assert np.array_equal(e1, e2)
    unit = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    sim = unit @ unit.T
    within = np.r_[sim[:6, :6][np.triu_indices(6, 1)], sim[6:, 6:][np.triu_indices(6, 1)]].mean()
    across = sim[:6, 6:].mean()
    assert within > across + 0.5


def test_paper_settings_are_the_defaults(mods):
    import inspect

    sig = inspect.signature(mods["deepwalk"].deepwalk)
    assert {k: sig.parameters[k].default for k in mods["deepwalk"].PAPER_SETTINGS} == {
        "walks_per_node": 10, "walk_length": 80, "dim": 128, "window": 5,
    }  # fmt: skip
    assert mods["detector"].Detector.paper_params() == mods["deepwalk"].PAPER_SETTINGS


# -- the graph and Algorithm 1 -----------------------------------------------------------------------------------------------


def test_fraud_node_links_only_the_given_fraud_rows(mods):
    pool = mods["pooling"]
    codes = pool.encode(np.array([1, 1, 2]), np.array([10, 11, -1]))
    indptr, indices, first_txn = pool.build_graph(codes, np.array([1, 0, 1]))
    n_a, n_m = 2, 2
    assert first_txn == n_a + n_m
    fraud_node = len(indptr) - 2
    neigh = set(indices[indptr[fraud_node] : indptr[fraud_node + 1]].tolist())
    assert neigh == {first_txn + 0, first_txn + 2}  # only rows 0 and 2
    # a transaction without a counterparty has a single edge (its account); the others have two
    degs = np.diff(indptr)[first_txn : first_txn + 3]
    assert list(degs) == [3, 2, 2]  # row0: account, merchant, fraud; row1: account, merchant; row2: account, fraud


def _index(mods):
    pool = mods["pooling"]
    # training: (account, counterparty, id, time); embeddings are the row number so the case taken is readable
    ev = _events([(1, 10, 0, 1.0), (1, 10, 1, 5.0), (1, 11, 2, 3.0), (2, 12, 3, 2.0), (3, 11, 4, 4.0)])
    codes = pool.encode(ev["account_id"].to_numpy(), ev["counterparty_id"].to_numpy())
    emb = np.arange(5, dtype="float32")[:, None] * np.ones((1, 2), dtype="float32")
    return pool.PoolingIndex.build(codes, ev["event_time"].to_numpy(), emb, fallback=np.array([-7.0, -7.0]))


def test_algorithm_one_four_cases(mods):
    idx = _index(mods)
    emb, case = idx.embed(
        np.array([1, 1, 2, 9, 9, 9]),  # account: known, known, known, unknown x3
        np.array([10, 12, 99, 11, 99, -1]),  # counterparty: shared, known but no shared txn, unknown, known, unknown, none
    )
    assert list(case) == [0, 1, 1, 2, 3, 3]
    assert emb[0, 0] == 1.0  # most recent shared transaction of (1, 10): row 1 at time 5
    assert emb[1, 0] == pytest.approx((0 + 1 + 2) / 3)  # account 1 mean; the counterparty is ignored (cardholder side only)
    assert emb[2, 0] == 3.0  # account 2 has one transaction
    assert emb[3, 0] == pytest.approx((2 + 4) / 2)  # counterparty 11 mean
    assert list(emb[4]) == [-7.0, -7.0] and list(emb[5]) == [-7.0, -7.0]  # the graph-mean fallback


def test_embed_is_per_row_not_per_batch(mods):
    idx = _index(mods)
    acct, cp = np.array([1, 2, 9, 1]), np.array([10, 12, 11, 12])
    full, _ = idx.embed(acct, cp)
    singles = np.vstack([idx.embed(acct[i : i + 1], cp[i : i + 1])[0] for i in range(4)])
    assert np.array_equal(full, singles)


# -- the detector ------------------------------------------------------------------------------------------------------------


def _world(n: int = 3000, seed: int = 0):
    rng = np.random.default_rng(seed)
    acct = rng.integers(0, 150, n)
    fraud_cp = acct % 10 == 0  # accounts ending in 0 pay a small set of "bad" counterparties more often
    cp = np.where(fraud_cp & (rng.random(n) < 0.7), rng.integers(0, 4, n), rng.integers(4, 60, n))
    y = ((cp < 4) & (rng.random(n) < 0.6)).astype(int)
    t = np.sort(rng.random(n)) * 1000.0
    ev = pd.DataFrame({"event_id": np.arange(n), "event_time": t, "account_id": acct, "counterparty_id": cp})
    return ev, y


FAST = {"walks_per_node": 3, "walk_length": 10, "dim": 8, "window": 2, "n_estimators": 40, "early_stopping_rounds": 10}


def test_fit_score_save_load_and_leak_free_labels(mods, tmp_path):
    ev, y = _world()
    cut = 2400
    train = TrainView(events=ev.iloc[:cut], labels=y[:cut], X=None, cutoff=float(ev.event_time.iloc[cut]))
    det = mods["detector"].Detector(**FAST).fit(train)
    test_view = ScoreView(events=ev.iloc[cut:].reset_index(drop=True), X=None)
    s = det.score(test_view)
    assert s.shape == (len(ev) - cut,) and np.isfinite(s).all()
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y[cut:], s) > 0.65  # the embeddings carry the planted counterparty signal
    assert det._info["validation_pr_auc"] is not None  # validation ran through the inductive path
    d = det.save(tmp_path / "m")
    assert sorted(p.name for p in d.iterdir()) == ["detector.json", "head.txt", "index.npz"]
    from fraudkernel.detectors import BaseDetector

    loaded = BaseDetector.load(d)
    assert np.array_equal(loaded.score(test_view), s)


# -- a planted world whose fraud is separable by the network alone -----------------------------------------------------------


_ACCOUNT_MEAN = 1


def _planted(n: int = 4000, cut: int = 3000, seed: int = 0):
    """Ten account communities, each with its own counterparties; 6% of accounts also pay a shared ring, and those payments are
    the fraud. Nothing but who pays whom separates the classes."""
    rng = np.random.default_rng(seed)
    n_acct, n_cp, ring = 400, 150, 6
    acct = rng.integers(0, n_acct, n)
    cp = (acct % 10) * (n_cp // 10) + rng.integers(0, n_cp // 10, n) + ring
    to_ring = (acct < int(0.06 * n_acct)) & (rng.random(n) < 0.5)
    cp = np.where(to_ring, rng.integers(0, ring, n), cp)
    ev = pd.DataFrame(
        {"event_id": np.arange(n), "event_time": np.arange(n, dtype=float), "account_id": acct, "counterparty_id": cp}
    )
    return ev, to_ring.astype(int), cut


def _planted_auc(mods, *, permute: bool) -> tuple[float, float]:
    """(AUC on all test rows, AUC on the account-mean rows) at the benchmark DeepWalk setting. ``permute`` breaks the
    row alignment between transactions and vectors, the way an indexing bug would."""
    from sklearn.metrics import roc_auc_score

    params = yaml.safe_load((_FOLDER / "config.yaml").read_text(encoding="utf-8"))["detector"]["params"]
    ev, y, cut = _planted()
    det = mods["detector"].Detector(**params)
    if permute:
        real = det._embed_graph

        def broken(codes, fraud):
            emb, fallback = real(codes, fraud)
            return emb[np.random.default_rng(1).permutation(len(emb))], fallback

        det._embed_graph = broken
    det.fit(TrainView(events=ev.iloc[:cut], labels=y[:cut], X=None, cutoff=float(cut)))
    test = ev.iloc[cut:].reset_index(drop=True)
    s = det.score(ScoreView(events=test, X=None))
    _, case = det._embed(test)
    pooled = case == _ACCOUNT_MEAN
    yt = y[cut:]
    assert 5 <= yt[pooled].sum() < pooled.sum()
    return float(roc_auc_score(yt, s)), float(roc_auc_score(yt[pooled], s[pooled]))


def test_planted_network_fraud_is_caught_by_the_whole_pipeline(mods):
    """Graph, DeepWalk, pooling and head together beat chance by a wide margin when fraud is a network pattern, on all test rows
    and on the rows that only get an account mean."""
    overall, pooled = _planted_auc(mods, permute=False)
    assert overall > 0.8 and pooled > 0.75


def test_planted_check_has_teeth(mods):
    """The same check collapses when the vectors no longer belong to their rows, so it would catch an alignment bug."""
    overall, _ = _planted_auc(mods, permute=True)
    assert overall < 0.7


def test_docs_state_the_negatives_the_benchmark_used(mods):
    """The benchmark uses the detector default unless config.yaml sets negatives; the docs say that number."""
    params = yaml.safe_load((_FOLDER / "config.yaml").read_text(encoding="utf-8"))["detector"]["params"]
    used = mods["detector"].Detector(**params).get_params()["negatives"]
    for name in ("README.md", "paper.yaml"):
        assert f"{used} negatives in the benchmark run" in (_FOLDER / name).read_text(encoding="utf-8"), name


def test_validation_rows_are_not_in_the_stage_one_graph(mods, monkeypatch):
    """Stage 1 builds its graph from the fit split only: the validation rows are embedded by pooling, never by DeepWalk."""
    det_mod = mods["detector"]
    sizes: list[int] = []
    real = det_mod.build_graph

    def spy(codes, fraud):
        sizes.append(len(codes.account))
        return real(codes, fraud)

    monkeypatch.setattr(det_mod, "build_graph", spy)
    ev, y = _world(1000)
    train = TrainView(events=ev, labels=y, X=None, cutoff=1000.0)
    det_mod.Detector(**FAST).fit(train)
    assert sizes == [800, 1000]  # stage 1: first 80% by time; stage 2: all rows


def test_unarrived_labels_stay_out_of_the_fraud_node(mods, monkeypatch):
    det_mod = mods["detector"]
    seen: list[int] = []
    real = det_mod.build_graph

    def spy(codes, fraud):
        seen.append(int(np.asarray(fraud).sum()))
        return real(codes, fraud)

    monkeypatch.setattr(det_mod, "build_graph", spy)
    ev, y = _world(1000)
    arrived = y.copy()
    arrived[np.flatnonzero(y)[::2]] = 0  # half of the frauds have no label yet
    det_mod.Detector(**FAST).fit(TrainView(events=ev, labels=arrived, X=None, cutoff=1000.0))
    assert seen[-1] == int(arrived.sum()) < int(y.sum())


def test_single_class_fit_scores_zero(mods):
    ev, y = _world(400)
    det = mods["detector"].Detector(**FAST).fit(TrainView(events=ev, labels=np.zeros(len(ev), dtype=int), X=None, cutoff=1.0))
    assert np.array_equal(det.score(ScoreView(events=ev.iloc[:5], X=None)), np.zeros(5))


def test_score_does_not_rescan_history(mods):
    """A score call touches only the lookup tables built at fit: its cost does not depend on how many events were fitted."""
    import time

    ev, y = _world(6000)
    det = mods["detector"].Detector(**FAST).fit(TrainView(events=ev, labels=y, X=None, cutoff=1000.0))
    row = ScoreView(events=ev.iloc[:1], X=None)
    det.score(row)
    t0 = time.perf_counter()
    for _ in range(50):
        det.score(row)
    assert (time.perf_counter() - t0) / 50 < 0.01  # well under 10 ms a call
