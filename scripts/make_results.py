"""Generate results/results.json, the single source for every number in the README and docs.

    python scripts/make_results.py [--n-events 100000] [--seeds 0 1 2] [--out results]

Runs every scenario at every seed (the simulator seed changes the world and the model seed follows it, as in
notebook 01), then writes:

* ``results/results.json``      headline table (gradient boosting, mean over seeds), full score table, label maturity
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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HEADLINE_SCENARIOS = ["app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"]
HEADLINE_BASELINE = "gradient_boosting"
SCHEMA_VERSION = 1
HERE = Path(__file__).resolve().parent


def _load_score_table():
    spec = importlib.util.spec_from_file_location("score_table", HERE / "score_table.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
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


def headline(per_seed: pd.DataFrame, budget: float) -> dict[str, dict[str, float | None]]:
    """Mean over seeds of the gradient-boosting rows, with the notebook's max-recall ceiling and prevalence."""
    g = per_seed[per_seed.baseline == HEADLINE_BASELINE].copy()
    g["max_recall"] = np.minimum(1.0, np.ceil(budget * g["n_test"]) / g["test_fraud"])
    g["test_prevalence"] = g["test_fraud"] / g["n_test"]
    cols = ["auc", "recall_at_budget", "max_recall", "test_prevalence", "dollar_recall", "fp_per_tp"]
    m = g.groupby(["scenario", "protocol"])[cols].mean()
    out: dict[str, dict[str, float | None]] = {}
    for sc in HEADLINE_SCENARIOS:
        row: dict[str, float | None] = {}
        for proto, tag in (("honest_time", "honest"), ("naive_random", "naive")):
            for c in cols:
                name = {"recall_at_budget": "recall"}.get(c, c)
                row[f"{name}_{tag}"] = _clean(m.loc[(sc, proto), c])
        out[sc] = row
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


def build(n_events: int, seeds: tuple[int, ...], budget: float = 0.01) -> tuple[dict[str, Any], pd.DataFrame]:
    st = _load_score_table()
    scenarios = st.scenario_names()
    per_seed, mean = st.build_table_seeds(scenarios, seeds, n_events, budget)
    results = {
        "schema_version": SCHEMA_VERSION,
        "generator": "scripts/make_results.py",
        "n_events": n_events,
        "seeds": list(seeds),
        "budget": budget,
        "headline_model": HEADLINE_BASELINE,
        "headline_scenarios": HEADLINE_SCENARIOS,
        "headline": headline(per_seed, budget),
        "label_maturity": label_maturity(n_events),
        "score_table": [{k: _clean(v) for k, v in r.items()} for r in mean.to_dict("records")],
    }
    return results, mean


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-events", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    results, mean = build(a.n_events, tuple(a.seeds), a.budget)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    st = _load_score_table()
    mean.to_csv(out / "score_table.csv", index=False, float_format="%.6f")
    (out / "score_table.md").write_text(st.render_markdown(mean, a.budget, a.n_events, a.seeds))
    print(f"wrote {out / 'results.json'}, {out / 'score_table.csv'}, {out / 'score_table.md'}")


if __name__ == "__main__":
    main()
