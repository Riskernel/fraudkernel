"""Where the CATCHM benchmark score comes from: case shares, the learned head and reference checks, per scenario.

Usage (from the repository root): `python research/papers/catchm/diagnose.py [--out FILE] [--near-paper SCENARIO]`.
It is analysis only: it reads the simulator's truth for the test rows, which the detector never sees. Every section is
written to the output file as soon as it is ready. Default output: diagnostics.json in this folder (not a benchmark
record, so it sits outside results/ and the leaderboard does not read it).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

FOLDER = Path(__file__).resolve().parent
NEAR_PAPER = {"walks_per_node": 5, "walk_length": 40, "dim": 64, "window": 5}


def _auc(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None


def _ap(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import average_precision_score

    return round(float(average_precision_score(y, s)), 5) if 0 < y.sum() < len(y) else None


def _rate_score(train_key: pd.Series, y: np.ndarray, test_key: pd.Series) -> np.ndarray:
    """Smoothed training fraud rate of each test row's key: a direct lookup of past fraud on that account or counterparty."""
    base = float(y.mean())
    g = pd.Series(y).groupby(train_key.to_numpy()).agg(["sum", "count"])
    rate = (g["sum"] + base) / (g["count"] + 1.0)
    return test_key.map(rate).fillna(base).to_numpy("float64")


def _svd_reference(det: Any, dw: Any, pool: Any, train: pd.DataFrame, y: np.ndarray, times: np.ndarray, test: pd.DataFrame,
                   truth: np.ndarray, seed: int) -> dict[str, Any]:  # fmt: skip
    """Same graph, walks, pooling and head, but vectors from a factorised walk co-occurrence matrix instead of our skip-gram."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds

    p = det.get_params()
    codes = pool.encode(train["account_id"].to_numpy("int64"), train["counterparty_id"].to_numpy("int64"))
    indptr, indices, first = pool.build_graph(codes, y)
    n = len(indptr) - 1
    rng = np.random.default_rng(seed)
    active = np.flatnonzero(np.diff(indptr) > 0)
    co: Any = sp.csr_matrix((n, n), dtype="float32")
    for _ in range(p["walks_per_node"]):
        walks = dw.random_walks(indptr, indices, active, p["walk_length"], rng)
        for d in range(1, p["window"] + 1):
            a, b = walks[:, :-d].ravel(), walks[:, d:].ravel()
            co = co + sp.csr_matrix((np.ones(len(a), dtype="float32"), (a, b)), shape=(n, n))
    co = (co + co.T).tocoo()
    marginal = np.asarray(co.sum(axis=1)).ravel() + 1e-9
    pmi = np.log(co.data * marginal.sum() / (marginal[co.row] * marginal[co.col]))
    keep = pmi > 0
    m = sp.csr_matrix((pmi[keep], (co.row[keep], co.col[keep])), shape=(n, n))
    u, s, _ = svds(m, k=p["dim"], random_state=seed)
    emb = (u * np.sqrt(s)).astype("float32")[first : first + len(y)]
    index = pool.PoolingIndex.build(codes, times, emb, emb.mean(axis=0))
    x, _ = index.embed(test["account_id"].to_numpy("int64"), test["counterparty_id"].to_numpy("int64"))
    head = det._fit_head(emb, y, 100, None)
    scores = np.asarray(head.predict(x, num_threads=1))
    return {"test_auc": _auc(truth, scores), "test_pr_auc": _ap(truth, scores)}


def diagnose_world(scenario: str, seed: int, n_events: int, params: dict[str, Any], *, reference: bool) -> dict[str, Any]:
    from fraudkernel import bench
    from fraudkernel.detectors import ScoreView, TrainView
    from fraudkernel.detectors.registry import get

    det: Any = get("catchm", **params)
    pkg = sys.modules[type(det).__module__]
    base = type(det).__module__.rsplit(".", 1)[0]
    dw, pool = importlib.import_module(f"{base}.deepwalk"), importlib.import_module(f"{base}.pooling")
    task = bench.load(scenario, seed, n_events=n_events)
    train, test = task.train, task.test
    y = train["label_as_of"].to_numpy().astype(int)
    # the truth that bench.score() uses, in test row order
    truth = np.asarray(bench._world(scenario, seed, n_events)[1].y_test).astype(int)
    arrived = task.labels.set_index("event_id")["label"]
    joined = train["event_id"].map(arrived).fillna(0).to_numpy().astype(int)
    t0 = time.perf_counter()
    det.fit(TrainView(events=train.drop(columns="label_as_of"), labels=y, X=None, cutoff=task.cutoff))
    seconds = time.perf_counter() - t0
    view = ScoreView(events=test, X=None)
    scores = det.score(view)
    _, case = det._embed(test)
    cases = {}
    for i, name in enumerate(pool.CASE_NAMES):
        m = case == i
        cases[name] = {"share": round(float(m.mean()), 4), "fraud": int(truth[m].sum()), "auc": _auc(truth[m], scores[m])}
    emb = det._index.a["txn_emb"]
    fraud_accounts, fraud_cps = set(train["account_id"][y == 1]), set(train["counterparty_id"][y == 1])
    on_acct, on_cp = test["account_id"].isin(fraud_accounts).to_numpy(), test["counterparty_id"].isin(fraud_cps).to_numpy()
    out: dict[str, Any] = {
        "scenario": scenario, "seed": seed, "n_events": n_events, "params": params, "negatives": det.get_params()["negatives"],
        "train_rows": len(train), "train_fraud_labels": int(y.sum()),
        "train_labels_match_event_id_join": bool((joined == y).all()),
        "test_rows": len(test), "test_fraud": int(truth.sum()), "test_fraud_rate": round(float(truth.mean()), 5),
        "fit_seconds": round(seconds, 1), "best_rounds": det._info["best_rounds"],
        "head_auc_on_its_own_training_vectors": _auc(y, np.asarray(det._head.predict(emb, num_threads=1))),
        "test_auc": _auc(truth, scores), "test_pr_auc": _ap(truth, scores), "cases": cases,
        "test_rows_on_account_with_training_fraud": {"fraud": round(float(on_acct[truth == 1].mean()), 4),
                                                     "legit": round(float(on_acct[truth == 0].mean()), 4)},
        "test_rows_on_counterparty_with_training_fraud": {"fraud": round(float(on_cp[truth == 1].mean()), 4),
                                                          "legit": round(float(on_cp[truth == 0].mean()), 4)},
        "lookup_auc_account_fraud_rate": _auc(truth, _rate_score(train["account_id"], y, test["account_id"])),
        "lookup_auc_counterparty_fraud_rate": _auc(truth, _rate_score(train["counterparty_id"], y, test["counterparty_id"])),
    }  # fmt: skip
    if reference:
        times = pkg._times(train["event_time"])
        out["svd_reference"] = _svd_reference(det, dw, pool, train, y, times, test, truth, seed)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FOLDER / "diagnostics.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--near-paper", default=None, help="also fit this scenario with the larger DeepWalk in NEAR_PAPER")
    ap.add_argument("--n-events", type=int, default=None)
    a = ap.parse_args()
    from fraudkernel.bench.papers_check import _import_detector

    _import_detector(FOLDER, FOLDER.name)  # registers "catchm"; a second call would be refused
    cfg = yaml.safe_load((FOLDER / "config.yaml").read_text(encoding="utf-8"))
    n_events, params = a.n_events or cfg["n_events"], cfg["detector"]["params"]
    report: dict[str, Any] = {"what": "analysis run, not a benchmark record", "worlds": [], "near_paper": None}

    def flush() -> None:
        a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for sc in cfg["scenarios"]:
        report["worlds"].append(diagnose_world(sc, a.seed, n_events, params, reference=True))
        flush()
        print(json.dumps(report["worlds"][-1]), flush=True)
    if a.near_paper:
        report["near_paper"] = diagnose_world(a.near_paper, a.seed, n_events, {**params, **NEAR_PAPER}, reference=False)
        flush()
        print(json.dumps(report["near_paper"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
