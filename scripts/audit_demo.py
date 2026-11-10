"""Make a scored holdout file for ``fraudkernel audit`` from a simulated scenario.

    python scripts/audit_demo.py [--scenario cnp_card_testing] [--n-events 60000] [--seed 0] [--out PATH.parquet]

Trains gradient boosting on the first 60% of events with only the labels that had arrived by the cutoff,
scores the remaining 40%, and writes score, label, event time, label time and amount. The audit then
grades those scores the way a fraud team would after the fact.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    from fraudkernel import make
    from fraudkernel.baselines import GradientBoosting
    from fraudkernel.eval import honest_split
    from fraudkernel.features import build_features

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="cnp_card_testing")
    ap.add_argument("--n-events", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/audit_demo_scores.parquet")
    args = ap.parse_args()

    df = make(args.scenario, seed=args.seed, n_events=args.n_events)
    X = build_features(df, include_raw=True)
    split = honest_split(df, train_frac=0.6)
    model = GradientBoosting(seed=args.seed).fit(X.iloc[split.train_idx], split.y_train)
    out = df.iloc[split.test_idx][["event_time", "amount", "is_fraud", "observed_label", "label_time"]].copy()
    out["score"] = model.score(X.iloc[split.test_idx])
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(path, len(out), int(out["is_fraud"].sum()))


if __name__ == "__main__":
    main()
