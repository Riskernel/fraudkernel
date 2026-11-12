"""Generate results/results.json, the single source for every number in the README and docs.

    python scripts/make_results.py [--n-events 100000] [--seeds 0 1 ... 9] [--out results]

Runs every scenario at every seed (the simulator seed changes the world and the model seed follows it, as in
notebook 01), then writes:

* ``results/results.json``      headline (gradient boosting: mean, sd, 95% interval and every per-seed value), protocol gaps, score table, label maturity
* ``results/score_table.csv``   the same mean-over-seeds table as CSV
* ``results/score_table.md``    and as Markdown

The output is byte-identical across runs with the same arguments: no timestamps, no timings. The 1M-event
timing is machine dependent and lives in ``results/timing_1m.json`` (see ``scripts/bench_sim.py --json``).
The README block between the ``numbers`` markers is rendered from this JSON by ``scripts/render_readme.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HEADLINE_SCENARIOS = ["app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"]
HEADLINE_BASELINE = "gradient_boosting"
TUNED_BASELINE = "gradient_boosting_tuned"  # the regularised arm: same features, protocols and test rows, other settings
RAW_BASELINE = (
    "gradient_boosting_raw"  # the same protocols with raw observable columns only: no headline rests on one feature set
)
SCHEMA_VERSION = 2
PROTOCOL_TAGS = {
    "honest_time": "honest",
    "honest_exclude": "honest_exclude",
    "matured_labels": "matured",
    "oracle": "oracle",
    "naive_random": "naive",
}
METRIC_KEYS = {
    "recall_at_budget": "recall",
    "auc": "auc",
    "pr_auc": "pr_auc",
    "dollar_recall": "dollar_recall",
    "case_recall": "case_recall",
    "time_to_first_alert_h": "time_to_first_alert_h",
    "case_within_1h": "case_within_1h",
    "case_within_24h": "case_within_24h",
    "case_before_exit": "case_before_exit",
}
# metrics that also get seed-paired protocol gaps (the event-level recall gap is `gaps`; these are `unit_gaps`)
UNIT_GAP_METRICS = {
    "dollar_recall": "dollar_recall",
    "case_recall": "case_recall",
    "case_before_exit": "case_before_exit",
}
UNIT_GAPS = [("naive_vs_honest", "naive_random", "honest_time"), ("label_delay", "matured_labels", "honest_time")]
GAPS = [
    ("label_delay", "matured_labels", "honest_time"),
    ("label_noise", "oracle", "matured_labels"),
    ("naive_vs_honest", "naive_random", "honest_time"),
    ("immature_exclusion", "honest_exclude", "honest_time"),
]
HERE = Path(__file__).resolve().parent


def _sync_packaged() -> None:
    spec = importlib.util.spec_from_file_location("sync_packaged_results", HERE / "sync_packaged_results.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.sync()


def _load_score_table():
    spec = importlib.util.spec_from_file_location("score_table", HERE / "score_table.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_table"] = mod  # worker processes unpickle _job from here
    spec.loader.exec_module(mod)
    return mod


def _clean(v: Any) -> Any:
    """JSON-safe value: NaN/inf become None, numpy scalars become Python numbers."""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    return v


def _t95(n: int) -> float:
    from scipy import stats  # scikit-learn depends on scipy; this script is not part of the runtime package

    return float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")


def _spread(v: np.ndarray) -> dict[str, Any]:
    """Mean, sd, 95% t-interval of the mean over seeds, and every per-seed value."""
    v = np.asarray(v, dtype="float64")
    ok = v[np.isfinite(v)]
    n = len(ok)
    mean = float(ok.mean()) if n else float("nan")
    sd = float(ok.std(ddof=1)) if n > 1 else float("nan")
    half = _t95(n) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"mean": _clean(mean), "sd": _clean(sd), "lo": _clean(mean - half), "hi": _clean(mean + half),
            "n_seeds": n, "per_seed": [_clean(x) for x in v]}  # fmt: skip


def _paired(da: np.ndarray, db: np.ndarray) -> dict[str, Any]:
    """Seed-paired difference a minus b: spread, whether its interval includes 0, and how many seeds are above 0."""
    sp = _spread(da - db)
    sp["crosses_zero"] = bool(sp["lo"] is None or sp["lo"] <= 0 <= sp["hi"])
    d = np.asarray(da - db, dtype="float64")
    sp["n_positive"] = int((d > 0).sum())
    sp["n_negative"] = int((d < 0).sum())
    return sp


def headline(per_seed: pd.DataFrame, budget: float, baseline: str = HEADLINE_BASELINE) -> dict[str, dict[str, Any]]:  # noqa: C901
    """Gradient boosting on the same test rows: spread over seeds per protocol and metric, plus paired protocol gaps.

    ``gaps`` are seed-paired differences (a minus b) with their own 95% interval; ``crosses_zero`` is true when that
    interval includes 0, so the text must not claim a direction.
    """
    g = per_seed[per_seed.baseline == baseline].copy()
    g["max_recall"] = np.minimum(1.0, np.ceil(budget * g["n_test"]) / g["test_fraud"])
    g["test_prevalence"] = g["test_fraud"] / g["n_test"]
    out: dict[str, dict[str, Any]] = {}
    for sc in HEADLINE_SCENARIOS:
        row: dict[str, Any] = {}
        gs = g[g.scenario == sc]
        honest = gs[gs.protocol == "honest_time"].sort_values("seed")
        row["test_fraud"] = _spread(honest["test_fraud"].to_numpy())
        row["test_cases"] = _spread(honest["test_cases"].to_numpy()) if "test_cases" in honest else None
        row["max_recall"] = _spread(honest["max_recall"].to_numpy())
        row["test_prevalence"] = _spread(honest["test_prevalence"].to_numpy())
        for proto, tag in PROTOCOL_TAGS.items():
            d = gs[gs.protocol == proto].sort_values("seed")
            for col, name in METRIC_KEYS.items():
                if col in d:
                    row[f"{name}_{tag}"] = _spread(d[col].to_numpy())
        have = set(gs.protocol)  # an arm may score fewer protocols (the regularised arm has no honest_exclude)
        row["gaps"] = {}
        for gname, a, b in GAPS:
            if not {a, b} <= have:
                continue
            da = gs[gs.protocol == a].sort_values("seed")["recall_at_budget"].to_numpy()
            db = gs[gs.protocol == b].sort_values("seed")["recall_at_budget"].to_numpy()
            row["gaps"][gname] = _paired(da, db)
        row["unit_gaps"] = {}
        for mkey, mname in UNIT_GAP_METRICS.items():
            row["unit_gaps"][mname] = {}
            for gname, a, b in UNIT_GAPS:
                da = gs[gs.protocol == a].sort_values("seed")[mkey].to_numpy()
                db = gs[gs.protocol == b].sort_values("seed")[mkey].to_numpy()
                row["unit_gaps"][mname][gname] = _paired(da, db)
        out[sc] = row
    return out


def ablation(per_seed: pd.DataFrame, budget: float) -> dict[str, Any]:
    """Which feature family carries the naive-minus-honest gap: the point-in-time model with and without ``*_known_fraud``.

    Same seeds, same test rows, same model and settings; only the label-count columns differ. Reports, per scenario and
    metric, the naive-minus-honest gap of the full model, the gap without the label-count columns, and the seed-paired
    drop between the two (full minus ablated; positive means the label-count columns carry that much of the gap).
    """
    ABLATION_BASELINE = _load_score_table().ABLATION_BASELINE  # noqa: N806

    out: dict[str, Any] = {
        "model": ABLATION_BASELINE,
        "description": "the point-in-time gradient boosting without the *_known_fraud columns; honest_time and naive_random only",
        "scenarios": {},
    }
    if (per_seed.baseline == ABLATION_BASELINE).sum() == 0:
        return out
    for sc in HEADLINE_SCENARIOS:
        row: dict[str, Any] = {}
        for mkey, mname in (("recall_at_budget", "recall"), ("dollar_recall", "dollar_recall")):
            gap = {}
            for label, base in (("full", HEADLINE_BASELINE), ("without_known_fraud", ABLATION_BASELINE)):
                d = per_seed[(per_seed.scenario == sc) & (per_seed.baseline == base)]
                na = d[d.protocol == "naive_random"].sort_values("seed")[mkey].to_numpy()
                ho = d[d.protocol == "honest_time"].sort_values("seed")[mkey].to_numpy()
                gap[label] = _paired(na, ho)
                gap[f"honest_{label}"] = _spread(ho)
            gs = {lab: gap[lab] for lab in ("full", "without_known_fraud")}
            diff = _paired(
                np.asarray(gs["full"]["per_seed"], dtype="float64"),
                np.asarray(gs["without_known_fraud"]["per_seed"], dtype="float64"),
            )
            gs["drop_in_gap"] = diff
            gs["honest_full"], gs["honest_without_known_fraud"] = gap["honest_full"], gap["honest_without_known_fraud"]
            # honest model without the label-count columns minus the full honest model, seed-paired (positive: better without them)
            gs["honest_change"] = _paired(
                np.asarray(gap["honest_without_known_fraud"]["per_seed"], dtype="float64"),
                np.asarray(gap["honest_full"]["per_seed"], dtype="float64"),
            )
            row[f"naive_vs_honest_{mname}"] = gs
        out["scenarios"][sc] = row
    return out


def legacy_headline(per_seed: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """The older comparison (naive on a random 30% of all weeks, honest on the last 40%), kept as a secondary view."""
    g = per_seed[(per_seed.baseline == HEADLINE_BASELINE) & per_seed.protocol.str.startswith("legacy_")]
    out: dict[str, dict[str, Any]] = {}
    if g.empty:
        return out
    for sc in HEADLINE_SCENARIOS:
        gs = g[g.scenario == sc]
        out[sc] = {
            f"{name}_{tag}": _spread(gs[gs.protocol == f"legacy_{proto}"].sort_values("seed")[col].to_numpy())
            for proto, tag in (("honest_time", "honest"), ("naive_random", "naive"))
            for col, name in (("recall_at_budget", "recall"), ("auc", "auc"))
        }
    return out


def label_maturity(n_events: int) -> dict[str, float]:
    """Facts printed by notebook 01 section 1 (cnp_card_testing, seed 0)."""
    import fraudkernel

    df = fraudkernel.make("cnp_card_testing", seed=0, n_events=n_events)
    fraud = df[df.is_fraud == 1]
    lag = (fraud.label_time - fraud.event_time).dt.total_seconds() / 86400
    return {
        "scenario_seed": 0,
        "fraud_ever_labelled": _clean(fraud.label_time.notna().mean()),
        "median_days_to_label": _clean(lag.median()),
        "p90_days_to_label": _clean(lag.quantile(0.9)),
    }


def backend() -> dict[str, str]:
    """Which gradient-boosting library produced the numbers (LightGBM when installed, else scikit-learn)."""
    try:
        import lightgbm

        return {"name": "lightgbm", "version": lightgbm.__version__}
    except ImportError:
        import sklearn

        return {"name": "sklearn.HistGradientBoostingClassifier", "version": sklearn.__version__}


def build(
    n_events: int,
    seeds: tuple[int, ...],
    budget: float = 0.01,
    scenarios: list[str] | None = None,
    legacy: bool = True,
    with_ablation: bool = True,
    with_tuned: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    st = _load_score_table()
    scenarios = scenarios or st.scenario_names()
    per_seed, mean = st.build_table_seeds(scenarios, seeds, n_events, budget, legacy, with_ablation)
    tuned = None
    if with_tuned:  # separate jobs and cache keys (reg_*): the headline jobs above are never recomputed for it
        chosen: list[str] = list(scenarios)
        tuned = st.build_tuned_seeds([sc for sc in HEADLINE_SCENARIOS if sc in chosen], seeds, n_events, budget)
    results = {
        "schema_version": SCHEMA_VERSION,
        "generator": "scripts/make_results.py",
        "n_events": n_events,
        "seeds": list(seeds),
        "budget": budget,
        "headline_model": HEADLINE_BASELINE,
        "gradient_boosting_backend": backend(),
        "scenarios": scenarios,
        "headline_scenarios": HEADLINE_SCENARIOS,
        "headline": headline(per_seed, budget),
        "headline_raw_model": RAW_BASELINE,
        "headline_raw": headline(per_seed, budget, RAW_BASELINE),
        "legacy_headline": legacy_headline(per_seed),
        "ablation_no_known_fraud": ablation(per_seed, budget),
        "label_maturity": label_maturity(n_events),
        **(
            {"headline_tuned_model": TUNED_BASELINE, "headline_tuned": headline(tuned, budget, TUNED_BASELINE)}
            if tuned is not None
            else {}
        ),
        "score_table": [{k: _clean(v) for k, v in r.items()} for r in mean.to_dict("records")],
    }
    if tuned is not None:  # every row is kept in per_seed.csv; the mean score table lists the shipped models only
        per_seed = pd.concat([per_seed, tuned], ignore_index=True)
    return results, mean, per_seed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-events", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--out", default="results")
    ap.add_argument("--scenarios", nargs="+", default=None, help="default: every scenario")
    ap.add_argument("--no-ablation", action="store_true", help="skip the point-in-time-without-known_fraud ablation rows")
    ap.add_argument("--no-tuned", action="store_true", help="skip the regularised gradient-boosting arm (headline_tuned)")
    ap.add_argument("--no-legacy", action="store_true", help="skip the older random-30%%-versus-last-40%% rows")
    a = ap.parse_args(argv)

    results, mean, per_seed = build(
        a.n_events, tuple(a.seeds), a.budget, a.scenarios, not a.no_legacy, not a.no_ablation, not a.no_tuned
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    st = _load_score_table()
    mean.to_csv(out / "score_table.csv", index=False, float_format="%.6f")
    per_seed.to_csv(out / "per_seed.csv", index=False, float_format="%.6f")  # every row, so rendering never needs a refit
    (out / "score_table.md").write_text(st.render_markdown(mean, a.budget, a.n_events, a.seeds))
    if out.resolve() == (HERE.parent / "results").resolve():  # the packaged copy is written by the script, never by hand
        _sync_packaged()
    print(f"wrote {out / 'results.json'}, {out / 'score_table.csv'}, {out / 'score_table.md'}")


if __name__ == "__main__":
    main()
