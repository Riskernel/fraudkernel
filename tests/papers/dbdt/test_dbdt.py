"""dbdt contract tests: the soft-tree maths, both training losses, persistence and a learnable signal.

The detector is loaded from its folder the same way ``papers check`` loads it. Skipped when torch is not installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from fraudkernel.bench.papers_check import _import_detector  # noqa: E402
from fraudkernel.detectors import registry  # noqa: E402
from fraudkernel.detectors.base import BaseDetector, ScoreView, TrainView  # noqa: E402

FOLDER = Path(__file__).resolve().parents[3] / "research" / "papers" / "dbdt"


@pytest.fixture
def dbdt():
    registry.unregister("dbdt")
    mod = _import_detector(FOLDER, "dbdt")
    yield mod
    registry.unregister("dbdt")


def _synthetic(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f0", "f1", "f2", "f3"])
    logit = 2.0 * X["f0"].to_numpy() - 1.5 * X["f1"].to_numpy() - 1.5
    labels = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return X, labels


def _events(n: int) -> pd.DataFrame:
    return pd.DataFrame({"event_id": np.arange(n)})


def _fit(dbdt, X, labels, **kw):
    params = dict(n_trees=4, depth=2, hidden=4, epochs=2, batch_size=128)
    params.update(kw)
    train = TrainView(events=_events(len(X)), labels=labels, X=X, cutoff=0.0)
    return dbdt.Detector(**params).fit(train)


def _score(det, X) -> np.ndarray:
    return np.asarray(det.score(ScoreView(events=_events(len(X)), X=X)), dtype="float64")


def test_leaf_path_probabilities_sum_to_one(dbdt):
    gen = torch.Generator().manual_seed(1)
    P = dbdt.init_params(4, 2, 3, 5, gen)
    P["leaf"] = torch.ones_like(P["leaf"])
    x = torch.randn(6, 4, generator=gen)
    h, d, pi = dbdt.tree_forward(P, x)
    assert tuple(h.shape) == (6, 2)
    assert torch.allclose(h, torch.ones_like(h), atol=1e-6)  # leaves of ones: the path probabilities sum to 1
    assert tuple(d.shape) == (6, 2, 7) and tuple(pi.shape) == (6, 2, 7)
    assert bool(((d >= 0) & (d <= 1)).all())


def test_balance_penalty_is_smallest_at_an_even_split(dbdt):
    depth, trees, rows, nodes = 3, 2, 5, 7
    pi = torch.ones(rows, trees, nodes, dtype=torch.float64)
    even = dbdt.balance_penalty(torch.full((rows, trees, nodes), 0.5, dtype=torch.float64), pi, depth, 0.1)
    skewed = dbdt.balance_penalty(torch.full((rows, trees, nodes), 0.9, dtype=torch.float64), pi, depth, 0.1)
    assert float(even) < float(skewed)
    assert float(even) == pytest.approx(0.1 * 2.0 ** (-depth) * trees * nodes * float(np.log(2.0)), rel=1e-6)


def test_exp_residual_matches_the_formula_and_carries_no_gradient(dbdt):
    torch.manual_seed(0)
    h = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    r = dbdt.exp_residual(h, y, 10.0)
    assert not r.requires_grad
    hv = h.detach().numpy()
    prev = np.cumsum(hv, axis=1) - hv  # the trees before each tree
    yy = y.numpy()[:, None]
    assert np.allclose(r.numpy(), yy * np.exp(-yy * prev))


def test_auc_psi_matches_the_pairwise_closed_form(dbdt):
    rng = np.random.default_rng(3)
    y = np.array([1, 1, 1, 1, -1, -1, -1, -1, -1, -1], dtype=float)
    s = rng.random(10)
    p = 0.4  # the positive rate of the batch: 4 of 10
    pos, neg = s[y > 0], s[y < 0]
    a, b = pos.mean(), neg.mean()
    alpha = b - a
    got = dbdt.auc_psi(torch.tensor(s), torch.tensor(y), torch.tensor(a), torch.tensor(b), torch.tensor(alpha), p)
    pairs = (1.0 - pos[:, None] + neg[None, :]) ** 2
    expected = p * (1.0 - p) * (pairs.mean() - 1.0)
    assert float(got) == pytest.approx(expected, abs=1e-12)


def test_same_seed_gives_the_same_scores(dbdt):
    X, labels = _synthetic(400)
    a = _score(_fit(dbdt, X, labels), X)
    b = _score(_fit(dbdt, X, labels), X)
    assert np.array_equal(a, b)


def test_save_and_load_round_trip_without_pickle(dbdt, tmp_path):
    X, labels = _synthetic(400)
    det = _fit(dbdt, X, labels)
    before = _score(det, X)
    det.save(tmp_path)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    assert not any(p.suffix in {".pkl", ".pickle"} for p in files)
    for p in files:
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                _ = z.files
    loaded = BaseDetector.load(tmp_path)
    assert np.array_equal(before, _score(loaded, X))


def test_single_class_fit_gives_finite_constant_scores(dbdt):
    X, _ = _synthetic(200)
    s = _score(_fit(dbdt, X, np.zeros(200, dtype=int)), X)
    assert np.isfinite(s).all()
    assert np.allclose(s, s[0])


@pytest.mark.parametrize("mode", ["com", "sgd"])
def test_learns_a_synthetic_signal(dbdt, mode):
    from sklearn.metrics import roc_auc_score

    X, labels = _synthetic(3000, seed=1)
    train_X, test_X = X.iloc[:2000], X.iloc[2000:]
    det = _fit(dbdt, train_X, labels[:2000], mode=mode, n_trees=8, depth=3, hidden=8, epochs=8, batch_size=1024)
    assert roc_auc_score(labels[2000:], _score(det, test_X)) > 0.8
