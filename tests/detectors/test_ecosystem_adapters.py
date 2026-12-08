"""Tests for ecosystem adapters (sklearn, PyOD, River, XGBoost/CatBoost error handling) and GraphRingGBMDetector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fraudkernel
from fraudkernel import bench
from fraudkernel.detectors import (
    BaseDetector,
    CatBoostDetector,
    GraphRingGBMDetector,
    PyODDetectorAdapter,
    RiverStreamingAdapter,
    ScoreView,
    SklearnDetectorAdapter,
    TrainView,
    XGBoostDetector,
    build_views,
    get,
    list_detectors,
)
from fraudkernel.features import build_features


class _FakePyOD:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> _FakePyOD:
        self.mean_ = np.mean(X, axis=0)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None
        return np.linalg.norm(X - self.mean_, axis=1)


class _FakeRiver:
    """Minimal duck-typed online linear learner compatible with River's learn_one/predict_proba_one."""

    def __init__(self) -> None:
        self.pos_sum: dict[str, float] = {}
        self.n_pos = 0
        self.n_all = 0

    def learn_one(self, x: dict[str, float], y: int) -> None:
        self.n_all += 1
        if y == 1:
            self.n_pos += 1
            for k, v in x.items():
                self.pos_sum[k] = self.pos_sum.get(k, 0.0) + v

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        if self.n_all == 0:
            return {0: 1.0, 1: 0.0}
        base = self.n_pos / self.n_all
        dot = sum((self.pos_sum.get(k, 0.0) / max(self.n_pos, 1)) * v for k, v in x.items())
        p = float(1.0 / (1.0 + np.exp(-np.clip(0.01 * dot + base - 0.5, -20.0, 20.0))))
        return {0: 1.0 - p, 1: p}


def test_sklearn_adapter_supervised_and_unsupervised():
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X.iloc[0, 0] = np.nan  # verify deterministic median imputation
    y = (X["a"].fillna(0.0) > 0.3).astype(int).to_numpy()
    ev = pd.DataFrame({"event_id": np.arange(n)})
    tr = TrainView(events=ev, labels=y, X=X, cutoff=0.0)
    sc = ScoreView(events=ev.iloc[:20], X=X.iloc[:20])

    pipe = make_pipeline(StandardScaler(), LogisticRegression(random_state=0))
    det = SklearnDetectorAdapter(pipe, name="lr_pipe").fit(tr)
    scores = det.score(sc)
    assert scores.shape == (20,) and np.isfinite(scores).all()
    assert 0.0 <= scores.min() and scores.max() <= 1.0

    # Single-class training set returns constant score cleanly.
    const = SklearnDetectorAdapter(LogisticRegression()).fit(TrainView(events=ev, labels=np.zeros(n, dtype=int), X=X, cutoff=0.0))
    assert np.all(const.score(sc) == 0.0)

    # Unsupervised sklearn estimator using score_samples (negated).
    unsup = SklearnDetectorAdapter(IsolationForest(n_estimators=20, random_state=0), supervised=False).fit(tr)
    u_scores = unsup.score(sc)
    assert u_scores.shape == (20,) and np.isfinite(u_scores).all()

    with pytest.raises(NotImplementedError):
        det.save(PathLike := "/tmp/fk_unused")
    assert PathLike


def test_pyod_adapter_duck_typed_and_missing_dep_hint():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x": rng.normal(size=100), "y": rng.normal(size=100)})
    X.loc[5, "x"] = np.nan
    ev = pd.DataFrame({"event_id": np.arange(100)})
    det = PyODDetectorAdapter(_FakePyOD()).fit(TrainView(events=ev, labels=np.zeros(100, dtype=int), X=X, cutoff=0.0))
    probe = pd.DataFrame({"x": [0.0, 20.0], "y": [0.0, 20.0]})
    s = det.score(ScoreView(events=pd.DataFrame({"event_id": [100, 101]}), X=probe))
    assert s[1] > s[0] and det.paradigm == "anomaly" and det.requires.labels is False
    with pytest.raises((ImportError, ValueError)):
        PyODDetectorAdapter.from_name("DefinitelyNotARealPyODModel")


def test_river_streaming_adapter_chronological_and_delayed_labels():
    df = fraudkernel.make("ato_payout_change", seed=0, n_events=1_500)
    X = build_features(df, use_labels=False)
    adapter = RiverStreamingAdapter(_FakeRiver())
    # Prequential delayed-label replay learns ONLY from arrived labels before each event.
    cutoff = float(pd.Timestamp(df["event_time"].quantile(0.8)).timestamp())
    preq = adapter.fit_delayed_stream(df, X, cutoff=cutoff)
    assert preq.shape == (len(df),) and np.isfinite(preq).all()
    arrived_before_cut = int(
        ((df["observed_label"].notna()) & (df["label_time"].notna()) & (df["label_time"].astype("int64") / 1e9 <= cutoff)).sum()
    )
    assert adapter.n_learned <= arrived_before_cut

    # Standard TrainView fit + ScoreView score
    adapter2 = RiverStreamingAdapter(_FakeRiver())
    y = df["is_fraud"].to_numpy(dtype=int)
    adapter2.fit(TrainView(events=df.iloc[:300], labels=y[:300], X=X.iloc[:300], cutoff=cutoff))
    out = adapter2.score(ScoreView(events=df.iloc[300:350], X=X.iloc[300:350]))
    assert out.shape == (50,) and np.isfinite(out).all()


def test_graph_ring_gbm_registered_deterministic_and_pickle_free_save_load(tmp_path):
    names = {d["name"] for d in list_detectors()}
    assert "graph_ring_gbm" in names

    task = bench.load("ato_payout_change", seed=0, n_events=4_000)
    det1 = get("graph_ring_gbm", seed=0, n_estimators=25)
    assert isinstance(det1, GraphRingGBMDetector)
    assert det1.paradigm == "graph" and det1.requires.graph is True

    tr, sc = build_views(task, det1.requires, include_raw=True, use_labels=True)
    det1.fit(tr)
    s1 = det1.score(sc)
    assert s1.shape == (len(sc.events),) and np.isfinite(s1).all()

    # Deterministic re-fit reproduces identical scores.
    det2 = get("graph_ring_gbm", seed=0, n_estimators=25).fit(tr)
    np.testing.assert_allclose(s1, det2.score(sc), rtol=0.0, atol=0.0)

    # Save/load round-trip when LightGBM is installed: only .txt and .json files, exact score match.
    pytest.importorskip("lightgbm")
    saved = det1.save(tmp_path / "ring_gbm")
    files = [p for p in saved.rglob("*") if p.is_file()]
    assert files and all(p.suffix in {".json", ".txt"} for p in files)
    loaded = BaseDetector.load(saved)
    np.testing.assert_allclose(s1, loaded.score(sc), rtol=0.0, atol=0.0)


def test_xgboost_and_catboost_params_and_optional_import(monkeypatch, tmp_path):
    import importlib
    import json
    import types

    xgb = XGBoostDetector(seed=3, n_estimators=15)
    cb = CatBoostDetector(seed=3, iterations=15)
    assert xgb.get_params()["seed"] == 3 and cb.get_params()["iterations"] == 15
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]})
    ev = pd.DataFrame({"event_id": [1, 2, 3, 4]})
    tr = TrainView(events=ev, labels=np.array([0, 1, 0, 1]), X=X, cutoff=0.0)
    sc = ScoreView(events=ev, X=X)

    # Error branches when X is None or before fit
    for det in (xgb, cb):
        with pytest.raises(ValueError, match="TrainView.X is None"):
            det.fit(TrainView(events=ev, labels=np.array([0, 1, 0, 1]), X=None, cutoff=0.0))
        with pytest.raises(ValueError, match="ScoreView.X is None"):
            det.score(ScoreView(events=ev, X=None))
        with pytest.raises(RuntimeError, match="call fit first"):
            det.score(sc)

    # Mocked xgboost and catboost modules to test fit, single-class, score, and JSON save/load without pickle.
    class _FakeBoost:
        def __init__(self, **kw):
            self.kw = kw
            self.weights = [0.5, 0.5]

        def fit(self, arr, y):
            self.weights = [float(np.mean(arr[:, 0])), float(np.mean(y))]
            return self

        def predict_proba(self, arr):
            p = np.clip(0.1 * arr[:, 0] + self.weights[1], 0.0, 1.0)
            return np.column_stack([1.0 - p, p])

        def save_model(self, path, format=None):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"weights": self.weights}, fh)

        def load_model(self, path, format=None):
            with open(path, encoding="utf-8") as fh:
                self.weights = json.load(fh)["weights"]

    fake_xgb = types.SimpleNamespace(XGBClassifier=_FakeBoost)
    fake_cb = types.SimpleNamespace(CatBoostClassifier=_FakeBoost)
    fake_pyod = types.SimpleNamespace(ECOD=_FakePyOD)
    real_import = importlib.import_module

    def _mock_import(name: str, *args, **kwargs):
        if name == "xgboost":
            return fake_xgb
        if name == "catboost":
            return fake_cb
        if name == "pyod.models.ecod":
            return fake_pyod
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _mock_import)

    # Test XGBoost fit/score/save/load + single class
    xgb.fit(tr)
    s_xgb = xgb.score(sc)
    assert s_xgb.shape == (4,)
    xgb_dir = xgb.save(tmp_path / "xgb")
    xgb2 = XGBoostDetector()
    xgb2._set_state(xgb._get_state())
    xgb2._load_files(xgb_dir)
    np.testing.assert_allclose(s_xgb, xgb2.score(sc))
    xgb_const = XGBoostDetector().fit(TrainView(events=ev, labels=np.zeros(4, dtype=int), X=X, cutoff=0.0))
    assert np.all(xgb_const.score(sc) == 0.0)

    # Test CatBoost fit/score/save/load + single class
    cb.fit(tr)
    s_cb = cb.score(sc)
    assert s_cb.shape == (4,)
    cb_dir = cb.save(tmp_path / "cb")
    cb2 = CatBoostDetector()
    cb2._set_state(cb._get_state())
    cb2._load_files(cb_dir)
    np.testing.assert_allclose(s_cb, cb2.score(sc))
    cb_const = CatBoostDetector().fit(TrainView(events=ev, labels=np.ones(4, dtype=int), X=X, cutoff=0.0))
    assert np.all(cb_const.score(sc) == 1.0)

    # Test PyOD from_name via monkeypatch + save refusal + missing-X / unfitted guards
    pyod_ecod = PyODDetectorAdapter.from_name("ECOD")
    assert pyod_ecod.name == "pyod_ecod"
    with pytest.raises(RuntimeError, match="call fit first"):
        pyod_ecod.score(sc)
    with pytest.raises(ValueError, match="TrainView.X is None"):
        pyod_ecod.fit(TrainView(events=ev, labels=np.zeros(4, dtype=int), X=None, cutoff=0.0))
    with pytest.raises(NotImplementedError):
        pyod_ecod.save(tmp_path / "pyod")


def test_adapter_error_and_fallback_branches():
    from sklearn.svm import LinearSVC

    rng = np.random.default_rng(2)
    X = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
    y = (X["a"] > 0).astype(int).to_numpy()
    ev = pd.DataFrame({"event_id": np.arange(40), "event_time": np.arange(40, dtype=float)})
    tr = TrainView(events=ev, labels=y, X=X, cutoff=40.0)
    sc = ScoreView(events=ev.iloc[:5], X=X.iloc[:5])

    # decision_function branch in SklearnDetectorAdapter
    svc = SklearnDetectorAdapter(LinearSVC(random_state=0)).fit(tr)
    assert svc.score(sc).shape == (5,)

    # Invalid estimator missing scoring methods
    class _BadEst:
        def fit(self, X, y=None):
            return self

    bad = SklearnDetectorAdapter(_BadEst()).fit(tr)
    with pytest.raises(TypeError, match="predict_proba"):
        bad.score(sc)
    with pytest.raises(RuntimeError, match="call fit first"):
        SklearnDetectorAdapter(_BadEst()).score(sc)

    # River score_one branch + error branches
    class _ScoreOnlyRiver:
        def learn_one(self, x, y):
            pass

        def score_one(self, x):
            return float(x.get("a", 0.0))

    rv = RiverStreamingAdapter(_ScoreOnlyRiver())
    with pytest.raises(RuntimeError, match="call fit first"):
        rv.score(sc)
    rv.fit(tr)
    assert rv.score(sc).shape == (5,)
    with pytest.raises(ValueError, match="same length"):
        rv.fit_delayed_stream(ev.iloc[:2], X)

    # GraphRingGBMDetector works without view.graph (builds GraphIndex internally) + unfitted error
    gr = GraphRingGBMDetector(seed=0, n_estimators=5)
    with pytest.raises(RuntimeError, match="call fit first"):
        gr.score(sc)
    df = fraudkernel.make("ato_payout_change", seed=0, n_events=1_200)
    Xf = build_features(df, use_labels=False)
    gr.fit(TrainView(events=df.iloc[:800], labels=df["is_fraud"].to_numpy()[:800], X=Xf.iloc[:800], cutoff=0.0, graph=None))
    out = gr.score(ScoreView(events=df.iloc[800:900], X=Xf.iloc[800:900], graph=None))
    assert out.shape == (100,) and np.isfinite(out).all()


def test_sklearn_unsupervised_outlier_polarity_isolation_forest_and_ocsvm():
    from sklearn.svm import OneClassSVM

    rng = np.random.default_rng(11)
    inliers = rng.normal(loc=0.0, scale=0.3, size=(200, 2))
    outliers = np.array([[20.0, 20.0], [-20.0, 20.0], [20.0, -20.0], [-20.0, -20.0]])
    X_tr = pd.DataFrame(inliers, columns=["a", "b"])
    X_te = pd.DataFrame(np.vstack([inliers[:10], outliers]), columns=["a", "b"])
    tr = TrainView(
        events=pd.DataFrame({"event_id": np.arange(len(X_tr))}),
        labels=np.zeros(len(X_tr), dtype=int),
        X=X_tr,
        cutoff=0.0,
    )
    sc = ScoreView(events=pd.DataFrame({"event_id": np.arange(len(X_te))}), X=X_te)

    for est in (IsolationForest(n_estimators=50, random_state=0), OneClassSVM(nu=0.05, gamma="scale")):
        det = SklearnDetectorAdapter(est, supervised=False).fit(tr)
        scores = det.score(sc)
        assert scores.shape == (14,) and np.isfinite(scores).all()
        assert float(scores[10:].min()) > float(scores[:10].max()), f"polarity inverted for {type(est).__name__}"


def test_river_delayed_stream_rejects_nonpositive_lag_and_same_timestamp_leakage():
    class _CountingRiver:
        def __init__(self) -> None:
            self.learned: list[tuple[float, int]] = []

        def learn_one(self, x: dict[str, float], y: int) -> None:
            self.learned.append((float(x["x"]), int(y)))

        def score_one(self, x: dict[str, float]) -> float:
            return float(len(self.learned))

    events = pd.DataFrame(
        {
            "event_id": [0, 1, 2, 3, 4],
            "event_time": [10.0, 20.0, 30.0, 40.0, 40.001],
            # Row 0: zero-lag (lt == t); Row 1: negative-lag (lt < t); Row 2: valid lag arriving at 40.0.
            "observed_label": [1.0, 1.0, 1.0, np.nan, np.nan],
            "label_time": [10.0, 15.0, 40.0, np.nan, np.nan],
        }
    )
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})
    model = _CountingRiver()
    adapter = RiverStreamingAdapter(model)
    scores = adapter.fit_delayed_stream(events, X)

    # Zero-lag and negative-lag labels are dropped; Row 2's label arrives AT t=40.0 so Row 3 (at t=40.0) must NOT see it;
    # only Row 4 (at t=40.001 > 40.0) sees the learned update.
    np.testing.assert_allclose(scores, [0.0, 0.0, 0.0, 0.0, 1.0])
    assert adapter.n_learned == 1
    assert model.learned == [(2.0, 1)]
