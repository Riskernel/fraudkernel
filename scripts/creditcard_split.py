"""Random split versus time-ordered split on the real ULB ``creditcard.csv`` data. Writes results/creditcard_split.json.

    python scripts/creditcard_split.py [--seeds 0 1 ... 9] [--out results] [--data-home ~/.cache/fraudkernel]

The data (284,807 card transactions over two days, 492 fraud; Dal Pozzolo et al., ULB Machine Learning Group, ODbL) is
downloaded at run time from OpenML (dataset "creditcard", id 1597) and cached under ``--data-home``. It is never
committed or redistributed by this repository. Needs network access the first time and scikit-learn only.

Both protocols train the repo's gradient-boosting baseline on the 28 anonymised components and the amount, and are scored
at the repo's alert budget (recall at the top 1% of test rows) and PR-AUC:

* ``random``: a seeded random 70/30 split of all rows (the habit this repository argues against).
* ``time``: train on the first 70% of the two days, test on the last 30%.

The two differ in training rows and in test rows, so the gap mixes the leak with a different test window; it is reported
as it is. ``Time`` spans two days, so a day-clustered bootstrap has two clusters: the intervals here resample whole
hours instead (48 blocks) and are labelled as such. The spread across seeds is model and split seed only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BUDGET = 0.01
TEST_SHARE = 0.3
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"  # OpenML dataset "creditcard", id 1597


def load_creditcard(data_home: str | None = None) -> pd.DataFrame:
    """Download (and cache) the ULB creditcard ARFF from OpenML; returns Time, V1..V28, Amount, Class (0/1).

    ``sklearn.datasets.fetch_openml`` drops ``Time`` (OpenML marks it as the row identifier), and the time split needs it, so
    the ARFF is read directly. The file is cached under ``data_home`` and never committed.
    """
    import urllib.request

    home = Path(data_home or Path.home() / ".cache" / "fraudkernel")
    home.mkdir(parents=True, exist_ok=True)
    path = home / "creditcard_1597.arff"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(ARFF_URL, tmp)  # noqa: S310 (fixed https URL)
        tmp.replace(path)
    with open(path, encoding="utf-8") as fh:
        names: list[str] = []
        for line in fh:
            if line.lower().startswith("@attribute"):
                names.append(line.split()[1])
            elif line.lower().startswith("@data"):
                break
        df = pd.read_csv(fh, header=None, names=names, quotechar="'")
    df["Class"] = pd.to_numeric(df["Class"]).astype(int)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def _scores(df: pd.DataFrame, train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    from fraudkernel.baselines import GradientBoosting

    X = df[FEATURES]
    m = GradientBoosting(seed=seed)
    m.fit(X.iloc[train], df["Class"].to_numpy()[train])
    return np.asarray(m.score(X.iloc[test]), dtype="float64")


def _metrics(y: np.ndarray, s: np.ndarray, hour: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    from fraudkernel.eval import metrics as M
    from fraudkernel.eval.stats import bootstrap_ci

    return {
        "test_rows": int(len(y)),
        "test_fraud": int(y.sum()),
        "recall_at_budget": bootstrap_ci(
            lambda yy, ss: M.recall_at_budget(yy, ss, BUDGET), y, s, n_boot=n_boot, seed=seed, cluster=hour
        ),
        "pr_auc": bootstrap_ci(M.pr_auc, y, s, n_boot=n_boot, seed=seed, cluster=hour),
    }


def _spread(v: list[float]) -> dict[str, Any]:
    a = np.asarray(v, dtype="float64")
    sd = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    return {"mean": float(a.mean()), "sd": sd, "per_seed": [float(x) for x in a]}


def run(df: pd.DataFrame, seeds: tuple[int, ...] = tuple(range(10)), n_boot: int = 1000) -> dict[str, Any]:
    """The comparison on a frame with Time, V1..V28, Amount and Class. Pure function of its inputs."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    y_all = df["Class"].to_numpy().astype(int)
    hour = (df["Time"].to_numpy() // 3600).astype(int)
    n = len(df)
    n_test = int(round(n * TEST_SHARE))
    t_train, t_test = np.arange(n - n_test), np.arange(n - n_test, n)
    out: dict[str, Any] = {"seeds": list(seeds), "budget": BUDGET, "test_share": TEST_SHARE}
    per: dict[str, dict[str, list[float]]] = {p: {"recall": [], "pr_auc": []} for p in ("random", "time")}
    detail: dict[str, Any] = {}
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(n)
        r_test, r_train = np.sort(perm[:n_test]), np.sort(perm[n_test:])
        for name, tr, te in (("random", r_train, r_test), ("time", t_train, t_test)):
            s = _scores(df, tr, te, seed)
            m = _metrics(y_all[te], s, hour[te], n_boot if seed == seeds[0] else 1, seed)
            per[name]["recall"].append(m["recall_at_budget"]["estimate"])
            per[name]["pr_auc"].append(m["pr_auc"]["estimate"])
            if seed == seeds[0]:
                detail[name] = m
    out["rows"], out["fraud"] = n, int(y_all.sum())
    out["fraud_rate"] = float(y_all.mean())
    out["time_span_hours"] = float((df["Time"].max() - df["Time"].min()) / 3600.0)
    out["interval_note"] = (
        f"seed {seeds[0]} only: percentile bootstrap, {n_boot} resamples, whole hours resampled "
        f"({len(np.unique(hour))} hour blocks in the file; the file spans two days so a day-clustered interval would have 2 clusters)"  # noqa: E501
    )
    for name in ("random", "time"):
        out[name] = {
            "recall_at_budget": _spread(per[name]["recall"]),
            "pr_auc": _spread(per[name]["pr_auc"]),
            "seed_first": detail[name],
        }
    gaps: dict[str, Any] = {}
    for key in ("recall", "pr_auc"):
        d = np.asarray(per["random"][key]) - np.asarray(per["time"][key])
        sp = _spread(list(d))
        k = len(d)
        half = 0.0
        if k > 1:
            from scipy import stats

            half = float(stats.t.ppf(0.975, k - 1)) * sp["sd"] / math.sqrt(k)
        sp.update(lo=sp["mean"] - half, hi=sp["mean"] + half, crosses_zero=bool(sp["mean"] - half <= 0 <= sp["mean"] + half),
                  n_positive=int((d > 0).sum()), n_seeds=k)  # fmt: skip
        gaps[key] = sp
    out["gap_random_minus_time"] = gaps
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results")
    ap.add_argument("--data-home", default=str(Path.home() / ".cache" / "fraudkernel"))
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    try:
        df = load_creditcard(a.data_home)
    except Exception as exc:  # download failed: say so, write nothing
        print(f"could not download creditcard from OpenML: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    res = run(df, tuple(a.seeds), a.boot)
    res["source"] = (
        "OpenML dataset 'creditcard' (id 1597), ULB Machine Learning Group; downloaded at run time, not stored in this repo"
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "creditcard_split.json").write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    if out.resolve() == (Path(__file__).resolve().parents[1] / "results").resolve():  # packaged copy: written here, never by hand
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "sync_packaged_results", Path(__file__).with_name("sync_packaged_results.py")
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.sync()
    g = res["gap_random_minus_time"]["recall"]
    print(f"recall@1% random minus time: {g['mean']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}] over {g['n_seeds']} seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
