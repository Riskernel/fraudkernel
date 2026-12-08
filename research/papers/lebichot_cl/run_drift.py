"""Replay the test window day by day for each strategy and write the plasticity, stability and regret summary.

    python research/papers/lebichot_cl/run_drift.py --scenario cnp_card_testing --seed 0 --n-events 200000 --out DRIFT.md

Each strategy is fitted on the training window of the benchmark world, then replayed over the test window with the 7-day label
delay (labels of day t - 7 are absorbed on day t, final labels from the world's label stream). This is the drift evaluation of
the paper's Section 5 on simulated data; it is not part of the benchmark score, which scores the model as of the cutoff.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraudkernel import bench
from fraudkernel.bench.papers_check import _import_detector  # noqa: PLC2701 - the loader papers check uses
from fraudkernel.detectors import build_views, registry

HERE = Path(__file__).resolve().parent


def _table(t: pd.DataFrame) -> str:
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns)
    body = [
        "| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in t.itertuples(index=False)
    ]
    return "\n".join([head, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="cnp_card_testing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-events", type=int, default=200_000)
    ap.add_argument("--strategies", nargs="+", default=["batch", "retrain", "finetune", "frz", "frze"])
    ap.add_argument("--k", type=int, default=10, help="alerts per day for precision at k")
    ap.add_argument("--out", default=None, help="markdown file to write (default: print only)")
    args = ap.parse_args()

    registry.unregister(HERE.name)
    from importlib import import_module

    mod = _import_detector(HERE, HERE.name)
    drift = import_module(mod.__package__ + ".drift")
    task = bench.load(args.scenario, args.seed, n_events=args.n_events)
    lab = task.label_stream.set_index("event_id")["label"]
    lab_time = task.label_stream.set_index("event_id")["label_time"]
    late = float("nan")
    rows = []
    for strat in args.strategies:
        det = mod.Detector(strategy=strat)
        train_v, score_v = build_views(task, det.requires, include_raw=True, use_labels=True)
        det.fit(train_v)
        assert train_v.X is not None and score_v.X is not None
        X = pd.concat([train_v.X, score_v.X], ignore_index=True)
        ev = pd.concat([train_v.events, score_v.events], ignore_index=True)
        y = ev["event_id"].map(lab).fillna(0).to_numpy(dtype="float64")
        lt = drift.to_seconds(ev["event_id"].map(lab_time))
        day = drift.day_index(ev["event_time"], det._t0)  # noqa: SLF001
        first = int(drift.day_index(score_v.events["event_time"], det._t0).min())  # noqa: SLF001
        last = int(day.max())
        late = drift.late_label_share(day, lt, y, gap=det.gap_days, t0=det._t0, first_day=first, last_day=last)  # noqa: SLF001
        res = drift.run_drift(det, X, ev["event_time"], y, first_day=first, last_day=last, k=args.k)
        rows.append(
            {"strategy": strat, **{k: res[k] for k in ("plasticity_mean", "diagonal_mean", "regret_mean", "regret_cells")}}
        )
        print(strat, rows[-1], flush=True)
    t = pd.DataFrame(rows)
    text = (
        f"# lebichot_cl drift summary: {args.scenario}, seed {args.seed}, {args.n_events} events (NOT the frozen spec)\n\n"
        f"Precision among the top {args.k} alerts per test day, 7-day label delay, test days {first} to {last}. "
        "plasticity_mean averages the matrix cells within 7 days of the diagonal, diagonal_mean the diagonal (the model in use "
        "that day), regret_mean the paper's regret (Eq. 5) over cells more than 7 days above the diagonal (positive = a later "
        "model did worse on that day than the model that had just received its labels). Simulated data: the numbers do not "
        "reproduce the paper's.\n\n"
        "Label delay: this is the paper's idealised protocol. On day t the model absorbs the final label of every event of day "
        "t - 7, whatever date that label really arrived in the simulated world, so labels that arrive later than that are used "
        f"earlier than a team could have seen them. In this run {late:.1%} of the fraud labels of the absorbed days arrived "
        "after the day they were absorbed (computed from the world's label times). The matrix measures the paper's setting, "
        "not what a team could observe. The same holds for the replay inside `fit`, "
        "which uses the labels as of the training cutoff. The cutoff falls inside a day, so the first replayed day "
        "can be served by a model whose delay is not exactly 7 days. "
        "regret_cells counts the cells whose reference accuracy is positive, so it differs by strategy and the regret_means "
        "average different cells.\n\n" + _table(t) + "\n"
    )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())
