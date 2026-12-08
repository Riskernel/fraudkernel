"""Train-versus-test drift check on the benchmark's own features (adversarial validation).

For one benchmark task this builds ``build_features(..., include_raw=True)`` on the bench's train window and test window,
reports the test/train mean ratio of every column, and fits a small gradient-boosting classifier that tries to tell a
train row from a test row. An AUC near 0.5 means the features carry no trace of world time; an AUC near 1 means a model
can read off the date from the features, so any score on the test window mixes skill with drift.

    python scripts/adversarial_validation.py --scenario cnp_card_testing --seed 3 --n-events 300000 \\
        --out results/adversarial_validation.json

The output file records the size, so a number is always quoted with the world it came from. No dependency beyond the core ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def drift_ratios(Xtr: pd.DataFrame, Xte: pd.DataFrame) -> dict[str, float]:
    """Test mean over train mean per column (NaN where the train mean is zero or undefined)."""
    mtr, mte = Xtr.mean(), Xte.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return {c: float(mte[c] / mtr[c]) if mtr[c] != 0 and np.isfinite(mtr[c]) else float("nan") for c in Xtr.columns}


def adversarial_auc(
    Xtr: pd.DataFrame, Xte: pd.DataFrame, *, seed: int = 0, max_rows: int = 200_000
) -> tuple[float, dict[str, float]]:
    """AUC of a classifier separating train rows from test rows (held-out rows), and each column's own AUC.

    Rows are subsampled to ``max_rows`` per side so the check stays quick at the full 2,000,000-event size.
    """
    rng = np.random.default_rng(seed)

    def take(X: pd.DataFrame) -> pd.DataFrame:
        return X.iloc[np.sort(rng.choice(len(X), size=min(len(X), max_rows), replace=False))] if len(X) > max_rows else X

    A, B = take(Xtr), take(Xte)
    Z = pd.concat([A, B], ignore_index=True)
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    idx = rng.permutation(len(Z))
    half = len(Z) // 2
    fit, hold = idx[:half], idx[half:]
    # Columns that are all-NaN in the fit rows carry no signal and fail binning on scikit-learn 1.9+/numpy 2.5+.
    fit_df = Z.iloc[fit]
    keep = [c for c in Z.columns if bool(fit_df[c].notna().any())] or list(Z.columns[:1])
    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=seed)
    clf.fit(fit_df[keep], y[fit])
    auc = float(roc_auc_score(y[hold], clf.predict_proba(Z.iloc[hold][keep])[:, 1]))
    # single-column AUCs say which feature carries the date (a model-free read of "who drifts")
    single = {}
    for c in Z.columns:
        v = Z[c].to_numpy("float64")
        ok = np.isfinite(v)
        single[c] = float(roc_auc_score(y[ok], v[ok])) if ok.sum() > 10 and len(np.unique(y[ok])) == 2 else float("nan")
    return auc, single


def measure(scenario: str, seed: int, n_events: int | None) -> dict:
    from fraudkernel import bench

    task = bench.load(scenario, seed, n_events=n_events)
    Xtr, Xte = task.features(include_raw=True)
    auc, single = adversarial_auc(Xtr, Xte, seed=seed)
    ratios = drift_ratios(Xtr, Xte)
    worst = sorted(((abs(np.log(r)) if r > 0 else np.inf, c) for c, r in ratios.items() if np.isfinite(r)), reverse=True)
    return {
        "scenario": scenario,
        "seed": seed,
        "n_events": n_events or bench.SPEC["n_events"],
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "adversarial_auc": round(auc, 4),
        "classifier": "sklearn HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1); half the rows fit, half held out",
        "ratios": {c: round(r, 3) for c, r in ratios.items()},
        "worst_ratio_columns": [c for _, c in worst[:5]],
        "single_column_auc_top5": dict(
            sorted(((c, round(a, 3)) for c, a in single.items() if np.isfinite(a)), key=lambda kv: -abs(kv[1] - 0.5))[:5]
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", default="cnp_card_testing")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--n-events", type=int, default=None, help="default: the spec size (2,000,000)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = measure(a.scenario, a.seed, a.n_events)
    print(json.dumps({k: v for k, v in res.items() if k != "ratios"}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
