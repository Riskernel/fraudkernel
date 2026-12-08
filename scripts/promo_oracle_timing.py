"""Why the oracle protocol alerts promo cases later than the honest one (``case_within_1h`` 0.027 against 0.240).

    python scripts/promo_oracle_timing.py [--n-events 400000] [--seed 0] [--out docs/assets/promo_oracle_timing.json]

Trains the headline gradient boosting under ``honest_time``, ``matured_labels`` and ``oracle`` on the SAME test rows
(``same_test_splits``) and reports, per protocol: the test rows, fraud events and alerts, how many alerts fell on fraud, the
share of cases alerted at all, within 1 h and within 24 h, the median hours to the first alert, and where in its case (rank of
the event by time, divided by the case size) the alerts fall. One seed and a small world: it explains the mechanism, it is not
a replacement for the 10-seed table in ``results/results.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import fraudkernel
from fraudkernel.baselines import GradientBoosting
from fraudkernel.eval import metrics as M
from fraudkernel.eval.splits import same_test_splits
from fraudkernel.features import build_features


def measure(n_events: int, seed: int) -> dict:
    df = fraudkernel.make("promo_abuse", seed=seed, n_events=n_events)
    X = build_features(df, include_raw=True)
    sp = same_test_splits(df, train_frac=0.6, seed=seed)
    out: dict = {"scenario": "promo_abuse", "n_events": n_events, "seed": seed, "budget": 0.01, "protocols": {}}
    for p in ("honest_time", "matured_labels", "oracle"):
        s = sp[p]
        model = GradientBoosting(seed=seed).fit(X.iloc[s.train_idx], s.y_train)
        score = np.asarray(model.score(X.iloc[s.test_idx]), dtype="float64")
        d = df.iloc[s.test_idx].reset_index(drop=True)
        alert = M.alert_mask(score, 0.01)
        t = d.event_time.astype("int64").to_numpy() / 1e9 if d.event_time.dtype.kind == "M" else d.event_time.to_numpy(float)
        c = d.assign(t=t, alert=alert, score=score)
        c = c[c.case_id >= 0]
        g = c.groupby("case_id").t
        first = g.min()
        fa = c[c.alert].groupby("case_id").t.min()
        lag = (fa - first.loc[fa.index]) / 3600.0
        c = c.assign(pos=(g.rank(method="first") - 1) / g.transform("size"))
        out["protocols"][p] = {
            "test_rows": int(len(d)), "fraud_events": int(s.y_test.sum()), "cases": int(len(first)),
            "alerts": int(alert.sum()), "alerts_on_fraud": int((alert & (s.y_test == 1)).sum()),
            "share_cases_alerted": float(len(fa) / len(first)),
            "share_within_1h": float((lag <= 1).sum() / len(first)),
            "share_within_24h": float((lag <= 24).sum() / len(first)),
            "median_hours_to_first_alert": float(lag.median()),
            "median_position_of_alerted_events_in_case": float(c.loc[c.alert, "pos"].median()),
            "mean_score_first_event_of_case": float(c.loc[c.pos == 0, "score"].mean()),
            "mean_score_later_events_of_case": float(c.loc[c.pos > 0, "score"].mean()),
        }  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-events", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/assets/promo_oracle_timing.json")
    a = ap.parse_args()
    res = measure(a.n_events, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
