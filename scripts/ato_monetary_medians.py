"""Median amounts of ``ato_payout_change`` over monetary events only (amount > 0).

    python scripts/ato_monetary_medians.py [--n-events 500000] [--seed 0] [--out docs/assets/ato_monetary_medians.json]

``results/stylized_facts.json`` takes the median over every event, and most account-takeover events (logins, profile and
payout-destination changes) carry no amount, so both of its medians are 0. This script gives the median over the events
that move money, from the same simulator call (``fraudkernel.make``) and the same quantile helper as
``scripts/stylized_facts.py``. It is a smaller world than that table (500,000 events instead of 1,000,000) so that it runs in
seconds; ``results/stylized_facts.json`` itself is not regenerated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import fraudkernel

SCENARIO = "ato_payout_change"


def measure(n_events: int, seed: int) -> dict:
    df = fraudkernel.make(SCENARIO, seed=seed, n_events=n_events)
    out: dict = {"scenario": SCENARIO, "n_events": n_events, "seed": seed, "unit": "USD"}
    for name, part in (("legit", df[df.is_fraud == 0]), ("fraud", df[df.is_fraud == 1])):
        a = part.amount.to_numpy("float64")
        m = a[a > 0]
        out[name] = {
            "events": int(a.size),
            "monetary_events": int(m.size),
            "share_monetary": float(m.size / a.size),
            "median_all_events": float(np.median(a)),
            "median_monetary": float(np.median(m)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-events", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/assets/ato_monetary_medians.json")
    a = ap.parse_args()
    res = measure(a.n_events, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
