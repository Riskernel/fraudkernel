"""Why ``hand_rules`` scores recall@1% near 0 on ``cnp_card_testing``: which rules fire on legitimate and on fraud rows.

    python scripts/hand_rules_diagnostic.py [--n-events 200000] [--seed 0] [--out docs/assets/hand_rules_cnp.json]

``HandRules`` adds one point per tripped rule and takes the max of ``*_cnt_1h`` over every entity (account, device, IP,
counterparty, referrer), so a busy merchant trips the velocity rule for ordinary customers. This writes the share of legitimate
and of fraud rows on which each entity's velocity column trips (>= 5), the share on which the combined velocity rule trips, and
the share of rows with a score of at least 1. It does not change the baseline or any benchmark number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fraudkernel
from fraudkernel.baselines import HandRules
from fraudkernel.eval import metrics as M
from fraudkernel.features import build_features


def measure(n_events: int, seed: int) -> dict:
    df = fraudkernel.make("cnp_card_testing", seed=seed, n_events=n_events)
    X = build_features(df, include_raw=True)
    y = df.is_fraud.to_numpy().astype(bool)
    hr = HandRules()
    thr = hr.velocity_1h
    cols = [c for c in X.columns if c.endswith("_cnt_1h")]
    trip = {c: (X[c].fillna(0) >= thr).to_numpy() for c in cols}
    any_vel = (X[cols].max(axis=1).fillna(0) >= thr).to_numpy()
    s = hr.fit(X, y).score(X)
    return {
        "scenario": "cnp_card_testing", "n_events": n_events, "seed": seed, "velocity_threshold": thr,
        "velocity_share_legit": {c: float(t[~y].mean()) for c, t in trip.items()},
        "velocity_share_fraud": {c: float(t[y].mean()) for c, t in trip.items()},
        "any_entity_velocity_share": {"legit": float(any_vel[~y].mean()), "fraud": float(any_vel[y].mean())},
        "share_of_rows_scoring_at_least_1": float((s >= 1).mean()),
        "recall_at_1pct": float(M.recall_at_budget(y, s, 0.01)),
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-events", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/assets/hand_rules_cnp.json")
    a = ap.parse_args()
    res = measure(a.n_events, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
