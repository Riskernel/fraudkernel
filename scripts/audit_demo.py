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
    from fraudkernel._cli_audit_demo import demo_scores

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="cnp_card_testing")
    ap.add_argument("--n-events", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/audit_demo_scores.parquet")
    args = ap.parse_args()

    out = demo_scores(seed=args.seed, n_events=args.n_events, scenario=args.scenario)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(path, len(out), int(out["is_fraud"].sum()))


if __name__ == "__main__":
    main()
