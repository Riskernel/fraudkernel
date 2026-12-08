"""Tiny hand-built event table in the simulator schema, for testing the ML modules alone.

Not a realistic world (that is ``fraudkernel.sim``); just enough structure to exercise
velocity features, delayed labels, friendly fraud and unreviewed events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400.0


def toy_world(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 30 * DAY, n))
    acct = rng.integers(0, 400, n)
    dev = acct // 2 + rng.integers(0, 3, n)
    amount = np.round(rng.lognormal(3.5, 1.0, n), 2)
    rail = rng.choice(["card", "rtp"], n, p=[0.8, 0.2])
    typ = np.full(n, "legit", dtype=object)
    fraud = np.zeros(n, dtype=bool)
    # typology 1: card testing burst on one device (many small amounts, fast)
    burst = rng.choice(max(n - 60, 1), 8 if n > 500 else 1, replace=False)
    for b in burst:
        sl = slice(b, b + 25)
        dev[sl] = 900 + b % 7
        acct[sl] = 1000 + np.arange(25)
        amount[sl] = rng.uniform(1, 5, 25).round(2)
        t[sl] = t[b] + np.sort(rng.uniform(0, 600, 25))
        fraud[sl] = True
        typ[sl] = "card_testing"
    # typology 2: takeover, large amount to a new beneficiary
    ato = rng.choice(np.flatnonzero(~fraud), min(60, n // 20), replace=False)
    amount[ato] = rng.uniform(800, 4000, ato.size).round(2)
    fraud[ato] = True
    typ[ato] = "ato_payout"
    order = np.argsort(t, kind="stable")
    t, acct, dev, amount, rail, typ, fraud = (a[order] for a in (t, acct, dev, amount, rail, typ, fraud))
    # labels: fraud is confirmed with a long delay; 10% never reviewed; friendly fraud on some legit
    delay = rng.exponential(10 * DAY, n)
    seen = fraud & (rng.random(n) > 0.1)
    friendly = (~fraud) & (rng.random(n) < 0.002)
    obs = np.where(seen | friendly, 1.0, np.where(rng.random(n) < 0.3, 0.0, np.nan))
    ltime = np.where(np.isnan(obs), np.nan, t + np.where(obs == 1, delay, 30 * DAY))
    return pd.DataFrame(
        {
            "event_id": np.arange(n),
            "event_time": t,
            "account_id": acct,
            "device_id": dev,
            "amount": amount,
            "rail": rail,
            "is_fraud": fraud,
            "observed_label": obs,
            "label_time": ltime,
            "typology": typ,
        }
    )
