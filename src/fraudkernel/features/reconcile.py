"""Point-in-time reconciliation of booked volume against settled cash, per entity (a partner account).

For an event at time t on entity E, three quantities use only events strictly before t:

* booked_due_usd: bookings (event_type 'payment') of E in [t - window, t - grace]. Bookings newer than the grace period
  are not yet due, so cash that has had no time to arrive is not counted against the entity.
* settled_usd: deposits (event_type 'deposit') of E in [t - window, t).
* settle_gap_usd = booked_due_usd - settled_usd, and settle_gap_ratio = settle_gap_usd / booked_due_usd (NaN when
  nothing is due).

The row is scored on booking events only; deposit rows and every other event type get NaN. Nothing at or after t is
read, so changing the future cannot move a past value (tests/ml/test_reconcile_features.py rewrites it and checks).
This is an illustrative reconciliation control on synthetic data, not a description of any company's process.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import DEFAULT_SCHEMA, Schema, to_seconds

DAY = 86400.0
COLUMNS = ("booked_due_usd", "settled_usd", "settle_gap_usd", "settle_gap_ratio")


def _sums(code: np.ndarray, t: np.ndarray, amt: np.ndarray, t0: float, span: float):
    """Sorted keys and a prefix sum of amounts for one event kind, grouped by entity code."""
    key = code.astype("float64") * span + (t - t0)
    order = np.argsort(key, kind="stable")
    return key[order], np.concatenate([[0.0], np.cumsum(amt[order])])


def reconcile_features(
    df: pd.DataFrame,
    entity: str = "account_id",
    *,
    window_days: float = 30.0,
    grace_days: float = 5.0,
    booking_type: str = "payment",
    settlement_type: str = "deposit",
    schema: Schema = DEFAULT_SCHEMA,
) -> pd.DataFrame:
    """Return booked_due_usd, settled_usd, settle_gap_usd and settle_gap_ratio aligned to df.index; see the module docstring."""
    if not 0 <= grace_days < window_days:
        raise ValueError("need 0 <= grace_days < window_days")
    t = to_seconds(df[schema.time])
    if np.isnan(t).any():
        raise ValueError(f"{schema.time} has missing values")
    amt = df[schema.amount].to_numpy("float64")
    kind = df["event_type"].astype(str).to_numpy()
    is_book, is_dep = kind == booking_type, kind == settlement_type
    ent = df[entity]
    ok = (ent >= 0).to_numpy()
    code = pd.factorize(ent.where(ent >= 0))[0].astype("int64")
    code = np.where(code >= 0, code, 0)
    t0 = float(t.min())
    W, G = window_days * DAY, grace_days * DAY
    span = float(t.max() - t0 + W + 1.0)
    if code.max(initial=0) * span >= 2.0**52:
        raise ValueError("time range x entity count too large for exact float64 keys")
    base = code.astype("float64") * span
    here = base + (t - t0)
    bk, bsum = _sums(code[is_book], t[is_book], amt[is_book], t0, span)
    dk, dsum = _sums(code[is_dep], t[is_dep], amt[is_dep], t0, span)
    lo_b = np.searchsorted(bk, here - W, side="left")
    # bookings at least grace old; all strictly before t because grace > 0 (the grace == 0 case is handled below)
    hi_b = np.searchsorted(bk, here - G, side="right")
    if grace_days == 0:
        hi_b = np.searchsorted(bk, here, side="left")  # no grace: still strictly before t
    lo_d = np.searchsorted(dk, here - W, side="left")
    hi_d = np.searchsorted(dk, here, side="left")  # strictly before t
    due = np.where(hi_b > lo_b, bsum[hi_b] - bsum[lo_b], 0.0)
    settled = np.where(hi_d > lo_d, dsum[hi_d] - dsum[lo_d], 0.0)
    gap = due - settled
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(due > 0, gap / due, np.nan)
    keep = is_book & ok
    out = {
        "booked_due_usd": due,
        "settled_usd": settled,
        "settle_gap_usd": gap,
        "settle_gap_ratio": ratio,
    }
    return pd.DataFrame({k: np.where(keep, v, np.nan) for k, v in out.items()}, index=df.index)
