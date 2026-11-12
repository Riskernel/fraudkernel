"""Reproducible baseline score table: every scenario x baseline x protocol.

    python scripts/score_table.py [--n-events 100000] [--seeds 0 1 2] [--out results]

Default is the mean over seeds 0 to 9 (10 seeds), the same protocol as notebook 01, so the gradient-boosting
rows equal its headline table. Every protocol is scored on the same final-period test rows (see
``fraudkernel.eval.same_test_splits``); the older "random 30% of all weeks versus last 40% of time" comparison is kept for
gradient boosting as the ``legacy_*`` rows. The feature table includes the raw observable columns. Writes results/score_table.csv and results/score_table.md. Both are byte-identical
across runs with the same arguments (single-threaded models, fixed seeds, no
timestamps, no timings). Wall-clock scoring time is machine dependent, so it goes
to results/scoring_time.csv only when --timing is passed and is never part of the table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_SCENARIOS = ["cnp_card_testing", "app_scam_mules", "ato_payout_change", "promo_abuse"]
METRICS = ["auc", "pr_auc", "recall_at_budget", "dollar_recall", "case_recall", "case_within_1h", "case_before_exit", "fp_per_tp"]
DEFAULT_SEEDS = tuple(range(10))


def scenario_names() -> list[str]:
    try:
        from fraudkernel import sim

        for attr in ("SCENARIOS", "list_scenarios"):
            obj = getattr(sim, attr, None)
            if obj is not None:
                return sorted(obj() if callable(obj) else obj)
    except ImportError:
        pass
    return DEFAULT_SCENARIOS


ABLATION_BASELINE = "gradient_boosting_no_known_fraud"
ABLATION_PROTOCOLS = ("honest_time", "naive_random")  # the two the naive-minus-honest gap needs


def _ablation_model():
    """Gradient boosting on the point-in-time table without the ``*_known_fraud`` label-count columns (everything else the same)."""
    from fraudkernel.baselines import GradientBoosting

    class GradientBoostingNoKnownFraud(GradientBoosting):
        name = ABLATION_BASELINE

        @staticmethod
        def _without_known_fraud(X: pd.DataFrame) -> pd.DataFrame:
            return X[[c for c in X.columns if not c.endswith("_known_fraud")]]

        def fit(self, X, y):
            super().fit(self._without_known_fraud(X), y)
            return self

        def score(self, X):
            return super().score(self._without_known_fraud(X))

    return GradientBoostingNoKnownFraud


def build_table(
    frames: dict[str, pd.DataFrame],
    budget: float = 0.01,
    seed: int = 0,
    timing: bool = False,
    legacy: bool = True,
    ablation: bool = False,
) -> pd.DataFrame:
    from fraudkernel.baselines import GradientBoosting, GradientBoostingRaw, default_baselines
    from fraudkernel.eval import compare_protocols
    from fraudkernel.features import build_features

    parts = []
    for name, df in frames.items():
        X = build_features(df, include_raw=True)
        res = compare_protocols(df, X, default_baselines(), budget=budget, seed=seed, timing_events=200 if timing else 0)
        raw = compare_protocols(df, X, [GradientBoostingRaw], budget=budget, seed=seed)  # same rows, raw columns only
        res = pd.concat([res, raw], ignore_index=True)
        if ablation:  # same X, same seed, same test rows; only honest and naive, the two the headline gap needs
            ab = compare_protocols(df, X, [_ablation_model()], budget=budget, seed=seed, protocols=ABLATION_PROTOCOLS)
            res = pd.concat([res, ab], ignore_index=True)
        if legacy:
            old = compare_protocols(df, X, [GradientBoosting], budget=budget, seed=seed, same_test=False)
            old["protocol"] = "legacy_" + old["protocol"].astype(str)
            res = pd.concat([res, old], ignore_index=True)
        res.insert(0, "scenario", name)
        parts.append(res)
    return pd.concat(parts, ignore_index=True)


def _job(args: tuple[str, int, int, float, bool, bool]) -> pd.DataFrame:
    import os
    from pathlib import Path

    import fraudkernel

    scenario, seed, n_events, budget, legacy, ablation = args
    # Optional resume cache (FK_JOB_CACHE=<dir>): a finished job is saved and reused, so a long run that is killed
    # part-way restarts where it stopped. The rows are the same either way; the cache only skips recomputation.
    cache_dir = os.environ.get("FK_JOB_CACHE")
    cached = None
    if cache_dir:
        cached = Path(cache_dir) / f"{scenario}_s{seed}_n{n_events}_b{budget}_l{int(legacy)}_a{int(ablation)}.pkl"
        if cached.exists():
            return pd.read_pickle(cached)
    t = build_table(
        {scenario: fraudkernel.make(scenario, seed=seed, n_events=n_events)}, budget, seed, legacy=legacy, ablation=ablation
    )
    t.insert(1, "seed", seed)
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        t.to_pickle(tmp)
        tmp.replace(cached)
    return t


TUNED_BASELINE = "gradient_boosting_tuned"
TUNED_PROTOCOLS = ("honest_time", "matured_labels", "oracle", "naive_random")  # the four the headline gaps need


def build_table_tuned(df: pd.DataFrame, scenario: str, budget: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """The regularised gradient boosting on the same point-in-time plus raw features, the same seed and the same shared test rows.

    Only the model differs from the headline rows built by :func:`build_table`; the splits come from the same
    ``same_test_splits`` call, so ``test`` rows are identical to the untuned arm.
    """
    from fraudkernel.baselines import GradientBoostingTuned
    from fraudkernel.eval import compare_protocols
    from fraudkernel.features import build_features

    X = build_features(df, include_raw=True)
    res = compare_protocols(df, X, [GradientBoostingTuned], budget=budget, seed=seed, protocols=TUNED_PROTOCOLS)
    res.insert(0, "scenario", scenario)
    return res


def _reg_job(args: tuple[str, int, int, float]) -> pd.DataFrame:
    """One (scenario, seed) of the regularised arm, with its own resume cache entry ``reg_*`` in ``FK_JOB_CACHE``."""
    import os
    from pathlib import Path

    import fraudkernel

    scenario, seed, n_events, budget = args
    cache_dir = os.environ.get("FK_JOB_CACHE")
    cached = None
    if cache_dir:
        cached = Path(cache_dir) / f"reg_{scenario}_s{seed}_n{n_events}_b{budget}.pkl"
        if cached.exists():
            return pd.read_pickle(cached)
    t = build_table_tuned(fraudkernel.make(scenario, seed=seed, n_events=n_events), scenario, budget, seed)
    t.insert(1, "seed", seed)
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        t.to_pickle(tmp)
        tmp.replace(cached)
    return t


def build_tuned_seeds(scenarios: list[str], seeds: tuple[int, ...], n_events: int, budget: float = 0.01) -> pd.DataFrame:
    """Per-seed rows of the regularised arm for every scenario and seed (``FK_WORKERS`` processes, resumable)."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(sc, seed, n_events, budget) for seed in seeds for sc in scenarios]
    workers = int(os.environ.get("FK_WORKERS", "4"))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_reg_job, jobs))
    else:
        parts = [_reg_job(j) for j in jobs]
    return pd.concat(parts, ignore_index=True)


def seed_label(seed: int | tuple[int, ...] | list[int]) -> str:
    """'seed 0' for one seed, 'mean of seeds 0, 1, 2' for several."""
    if isinstance(seed, int):
        return f"seed {seed}"
    return "mean of seeds " + ", ".join(str(s) for s in seed)


def build_table_seeds(
    scenarios: list[str],
    seeds: tuple[int, ...],
    n_events: int,
    budget: float = 0.01,
    legacy: bool = True,
    ablation: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every scenario at every seed; return (per-seed rows, mean over seeds).

    The simulator seed changes the world and the model seed follows it, exactly as notebook 01 does, so the
    gradient-boosting rows here equal the notebook's headline table. Jobs run in ``FK_WORKERS`` processes
    (default 4); the order of the result does not depend on it.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(sc, seed, n_events, budget, legacy, ablation) for seed in seeds for sc in scenarios]
    workers = int(os.environ.get("FK_WORKERS", "4"))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_job, jobs))
    else:
        parts = [_job(j) for j in jobs]
    per_seed = pd.concat(parts, ignore_index=True)
    keys = ["scenario", "baseline", "protocol"]
    num = [c for c in per_seed.columns if c not in (*keys, "seed")]
    # the ablation rows live in per_seed and results.json only; the score table lists the shipped models
    mean = per_seed[per_seed.baseline != ABLATION_BASELINE].groupby(keys, sort=False)[num].mean().reset_index()
    mean = mean[[*keys, *num]]
    for c in ("n_train", "n_test", "test_fraud", "test_cases"):
        mean[c] = mean[c].round().astype(int)
    return per_seed, mean


def render_markdown(table: pd.DataFrame, budget: float, n_events: int | None, seed: int | tuple[int, ...] | list[int]) -> str:
    gap_rows = []
    for (sc, bl), g in table.groupby(["scenario", "baseline"], sort=False):
        by = {r.protocol: r for r in g.itertuples()}
        if not {"honest_time", "matured_labels", "oracle", "naive_random"} <= set(by):
            continue
        gap_rows.append(
            f"| {sc} | {bl} | {by['honest_time'].recall_at_budget:.3f} | {by['honest_exclude'].recall_at_budget:.3f} | "
            f"{by['matured_labels'].recall_at_budget:.3f} | {by['oracle'].recall_at_budget:.3f} | "
            f"{by['naive_random'].recall_at_budget:.3f} | {by['honest_time'].pr_auc:.3f} | {by['honest_time'].auc:.3f} |"
        )
    head = (
        f"# Baseline score table\n\nAlert budget {budget:.0%} of events; {seed_label(seed)}; "
        f"events per scenario {n_events if n_events is not None else 'as supplied'}. "
        "Generated by `scripts/score_table.py`; do not edit by hand. Spread across seeds is in `results/results.json`.\n\n"
        "## Five training protocols on the same test rows\n\n"
        "Every protocol is scored on the same final-period test rows; only what training may see differs. "
        "`honest` trains on the past with labels as known at the cutoff; `honest_exclude` also drops the whole immature window "
        "(every row younger than 30 days before the cutoff, frauds and legitimate rows alike); `matured_labels` trains on the same past rows with final labels; `oracle` with ground truth; "
        "`naive_random` is a random sample of all other rows, future included, with final labels.\n\n"
        "| scenario | baseline | recall honest | recall honest_exclude | recall matured_labels | recall oracle "
        "| recall naive_random | PR-AUC honest | AUC honest |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(gap_rows) + "\n\n## Full metrics\n\n"
    )
    cols = [c for c in table.columns if c not in ("score_us_median",)]
    t = table[cols].copy()
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda v: "inf" if v == float("inf") else f"{v:.4f}")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return head + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-events", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="mean over these seeds (as notebook 01)")
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--out", default="results")
    ap.add_argument("--timing", action="store_true", help="also write machine-dependent scoring times")
    ap.add_argument("--scenarios", nargs="+", default=None, help="default: every scenario")
    ap.add_argument("--no-legacy", action="store_true", help="skip the older random-30%%-versus-last-40%% rows")
    a = ap.parse_args(argv)

    import fraudkernel

    if a.timing:
        frames = {s: fraudkernel.make(s, seed=a.seeds[0], n_events=a.n_events) for s in scenario_names()}
        table = build_table(frames, a.budget, a.seeds[0], True)
        seed_arg: int | list[int] = a.seeds[0]
    else:
        _, table = build_table_seeds(a.scenarios or scenario_names(), tuple(a.seeds), a.n_events, a.budget, not a.no_legacy)
        seed_arg = a.seeds
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.timing:
        table[["scenario", "baseline", "protocol", "score_us_median"]].to_csv(out / "scoring_time.csv", index=False)
        table = table.drop(columns="score_us_median")
    table.to_csv(out / "score_table.csv", index=False, float_format="%.6f")
    (out / "score_table.md").write_text(render_markdown(table, a.budget, a.n_events, seed_arg))
    print(f"wrote {out / 'score_table.md'} and {out / 'score_table.csv'}")


if __name__ == "__main__":
    main()
