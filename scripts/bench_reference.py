"""Reference scores for the frozen benchmark task: results/bench_v1.md and results/bench_v1.json.

    python scripts/bench_reference.py [--out results] [--seeds 0 1 ... 9] [--n-events 2000000]

Five reference models, each scored by ``fraudkernel.bench.score`` on every scenario and seed of ``fk-bench-v1``:

* ``hand_rules``: the repo's hand-written rules on point-in-time features (label stream included).
* ``isolation_forest``: unsupervised, on the same features.
* ``gb_raw``: gradient boosting on the raw observable columns only, no feature engineering.
* ``gb_pit``: gradient boosting on the raw columns plus point-in-time features (``task.features(include_raw=True)``): the
  repo's own baseline, which needs the label stream with arrival times.
* ``gb_pit_tuned``: the same features as ``gb_pit`` with a regularised gradient boosting
  (:class:`fraudkernel.baselines.GradientBoostingTuned`: 200-row leaves, row and column subsampling, 400 trees, settings fixed
  once and never tuned per seed). It is a reference row, not a change to the frozen task, so the spec version is unchanged.

The Markdown is deterministic for a given spec, seed list and library versions (single-threaded models, fixed seeds, no
timestamps). ``--n-events`` is for smoke runs only: a changed size is not the spec and is labelled as such.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OLD_MODELS = ("hand_rules", "isolation_forest", "gb_raw", "gb_pit")  # rows of these may come from the old cache files
MODELS_PROSE = (
    "Models: `hand_rules` (hand-written rules on point-in-time features), `isolation_forest` (unsupervised, same features), "
    "`gb_raw` (gradient boosting on the raw observable columns, no feature engineering), `gb_pit` (gradient boosting on raw plus "
    "point-in-time features built with the label stream: the repo's own baseline), `gb_pit_tuned` (the same features with a "
    "regularised gradient boosting: leaves of at least 200 rows, 80% row and column subsampling, 400 trees; it is one fixed "
    "regularised setting with no hyperparameter search, fixed once and not tuned per seed or on test rows; see `docs/design.md`)."
)

MODELS = (*OLD_MODELS, "gb_pit_tuned")
RAW_NUMERIC = ("amount", "geo_km", "session_sec", "category", "legacy_score")
RAW_CATEGORICAL = ("event_type", "counterparty_type")  # integer codes, one code per category seen in the world
RAW_ONE_HOT = ("rail",)  # one indicator column per rail
METRICS = ("recall_at_budget", "dollar_recall", "pr_auc", "case_recall")


def raw_design(task) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The raw observable columns of ``task.train`` and ``task.test``, no identifiers, no time, no engineering.

    Numeric columns pass through, ``event_type`` and ``counterparty_type`` become integer codes (categories taken from the
    whole stream so train and test share one code book) and ``rail`` is one-hot. Built from the task frames themselves, so
    nothing is lost to a name mismatch with the point-in-time frame.
    """
    cats = {c: pd.Categorical(task.stream[c]).categories for c in (*RAW_CATEGORICAL, *RAW_ONE_HOT)}

    def build(d: pd.DataFrame) -> pd.DataFrame:
        out = {c: d[c].to_numpy("float64") for c in RAW_NUMERIC}
        for c in RAW_CATEGORICAL:
            out[f"{c}_code"] = pd.Categorical(d[c], categories=cats[c]).codes.astype("float64")
        for c in RAW_ONE_HOT:
            for v in cats[c]:
                out[f"{c}_{v}"] = (d[c] == v).to_numpy("float64")
        return pd.DataFrame(out)

    return build(task.train), build(task.test)


def _fit_score(name: str, task, Xtr: pd.DataFrame, Xte: pd.DataFrame) -> np.ndarray:
    from fraudkernel.baselines import GradientBoosting, GradientBoostingTuned, HandRules, IsolationForestBaseline

    y = task.train["label_as_of"].to_numpy().astype(int)
    if name == "gb_raw":
        Xtr, Xte = raw_design(task)
    model = {
        "hand_rules": HandRules,
        "isolation_forest": IsolationForestBaseline,
        "gb_raw": GradientBoosting,
        "gb_pit": GradientBoosting,
        "gb_pit_tuned": GradientBoostingTuned,
    }[name]()
    model.fit(Xtr, y)
    return np.asarray(model.score(Xte), dtype="float64")


def _model_row(name: str, task, scenario: str, seed: int, n_events: int | None, Xtr, Xte) -> dict[str, Any]:
    from fraudkernel import bench

    r = bench.score(scenario, seed, _fit_score(name, task, Xtr, Xte), n_events=n_events, ci=False)  # estimates only
    row = {"scenario": scenario, "seed": seed, "model": name, "test_fraud": r["test_fraud"], "test_cases": r["test_cases"],
           "dollars_stoppable": r["dollars_stoppable"]}  # fmt: skip
    row.update({m: r[m]["estimate"] for m in METRICS})
    return row


def _cache_paths(
    cache_dir: str | None, scenario: str, seed: int, n_events: int | None, name: str
) -> tuple[Path | None, Path | None]:
    """(per-model cache file, old four-model cache file) for one job; both None without ``FK_JOB_CACHE``."""
    if not cache_dir:
        return None, None
    d = Path(cache_dir)
    return d / f"bench_{scenario}_s{seed}_n{n_events}_m{name}.pkl", d / f"bench_{scenario}_s{seed}_n{n_events}.pkl"


def _cached_row(cache_dir: str | None, scenario: str, seed: int, n_events: int | None, name: str) -> dict[str, Any] | None:
    """A finished row from the cache: the per-model file, else the row in the old file that held the first four models."""
    import pickle

    per_model, old = _cache_paths(cache_dir, scenario, seed, n_events, name)
    if per_model is not None and per_model.exists():
        return pickle.loads(per_model.read_bytes())
    if old is not None and old.exists() and name in OLD_MODELS:
        for row in pickle.loads(old.read_bytes()):
            if row["model"] == name:
                return row
    return None


def _job(args: tuple[str, int, int | None]) -> list[dict[str, Any]]:
    from fraudkernel import bench

    scenario, seed, n_events = args
    # Optional resume cache (FK_JOB_CACHE=<dir>): one pickle per (scenario, seed, n_events, model), written atomically, so
    # a killed run restarts where it stopped and a new reference model costs only its own fits. The old per-job file
    # `bench_{scenario}_s{seed}_n{n_events}.pkl` (the first four models in one list) is read, never rewritten. The rows are
    # the same either way; the cache only skips recomputation.
    import os
    import pickle

    cache_dir = os.environ.get("FK_JOB_CACHE")
    rows: dict[str, dict[str, Any]] = {}
    for name in MODELS:
        hit = _cached_row(cache_dir, scenario, seed, n_events, name)
        if hit is not None:
            rows[name] = hit
    if len(rows) < len(MODELS):
        task = bench.load(scenario, seed, n_events=n_events)
        Xtr, Xte = task.features(include_raw=True)
        for name in MODELS:
            if name in rows:
                continue
            rows[name] = _model_row(name, task, scenario, seed, n_events, Xtr, Xte)
            per_model, _ = _cache_paths(cache_dir, scenario, seed, n_events, name)
            if per_model is not None:
                per_model.parent.mkdir(parents=True, exist_ok=True)
                tmp = per_model.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(rows[name]))
                tmp.replace(per_model)
    return [rows[name] for name in MODELS]


def _fmt(v: pd.Series) -> str:
    v = v.dropna()
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else "n/a"


def render(df: pd.DataFrame, n_events: int, seeds: list[int]) -> str:
    from fraudkernel import bench

    spec = bench.spec()
    try:
        import lightgbm

        backend = f"LightGBM {lightgbm.__version__}"
    except ImportError:
        import sklearn

        backend = f"scikit-learn HistGradientBoosting {sklearn.__version__}"
    note = "" if n_events == spec["n_events"] and seeds == list(spec["seeds"]) else " **(not the frozen spec: smoke run)**"
    lines = [
        f"# {spec['version']} reference scores{note}",
        "",
        f"Generated by `scripts/bench_reference.py`; do not edit by hand. {n_events:,} events per world, seeds {seeds[0]} to {seeds[-1]} "  # noqa: E501
        f"({len(seeds)} seeds), alert budget {spec['budget']:.0%} of test rows, gradient boosting is {backend}. Cells are mean ± sd over seeds "  # noqa: E501
        "of the point estimate (the per-task intervals are in `results/bench_v1.json`). This is a yardstick, not a leaderboard.",
        "",
        MODELS_PROSE,
        "",
    ]
    cases = df[df.model == MODELS[0]].groupby("scenario")["test_cases"].agg(["min", "mean", "max"])
    lines += ["## Fraud cases per test window", "", "| scenario | min | mean | max |", "|---|---|---|---|"]
    lines += [f"| `{sc}` | {int(r['min'])} | {r['mean']:.1f} | {int(r['max'])} |" for sc, r in cases.iterrows()]
    lines.append("")
    lines += [
        f"The spec requires at least {spec['min_test_cases']} whole fraud cases per test window; the smallest here is {int(cases['min'].min())}.",  # noqa: E501
        "",
    ]
    names = {
        "recall_at_budget": "recall@1%",
        "dollar_recall": "dollar recall (`loss_usd`)",
        "pr_auc": "PR-AUC",
        "case_recall": "case recall",
    }
    for m in METRICS:
        lines += [
            f"## {names[m]}",
            "",
            "| scenario | " + " | ".join(f"`{x}`" for x in MODELS) + " |",
            "|---|" + "---|" * len(MODELS),
        ]
        for sc in spec["scenarios"]:
            g = df[df.scenario == sc]
            lines.append(f"| `{sc}` | " + " | ".join(_fmt(g[g.model == x][m]) for x in MODELS) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from fraudkernel import bench

    spec = bench.spec()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(spec["seeds"]))
    ap.add_argument("--scenarios", nargs="+", default=list(spec["scenarios"]))
    ap.add_argument("--n-events", type=int, default=spec["n_events"])
    a = ap.parse_args(argv)
    jobs = [(sc, sd, a.n_events) for sd in a.seeds for sc in a.scenarios]
    workers = int(os.environ.get("FK_WORKERS", "3"))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_job, jobs))
    else:
        parts = [_job(j) for j in jobs]
    df = pd.DataFrame([r for p in parts for r in p])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "bench_v1_rows.csv", index=False, float_format="%.6f")
    summary = {
        "version": spec["version"], "n_events": a.n_events, "seeds": a.seeds,
        "min_test_cases": int(df["test_cases"].min()),
        "rows": json.loads(df.replace({np.nan: None}).to_json(orient="records")),
    }  # fmt: skip
    assert all(not (isinstance(v, float) and math.isnan(v)) for v in [summary["min_test_cases"]])
    (out / "bench_v1.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    (out / "bench_v1.md").write_text(render(df, a.n_events, a.seeds))
    print(f"wrote {out / 'bench_v1.md'}")


if __name__ == "__main__":
    main()
