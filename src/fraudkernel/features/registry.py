"""Registry features for sign-up tables: how fast the registry is growing.

One small point-in-time feature for the customer-list-padding case (episode 003). :func:`signup_burst` looks, for each
sign-up row, only at sign-ups strictly before that row. The audit-date check that reads later events lives in the
eval package, outside this feature package, so no detector or serve path can reach it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import DEFAULT_SCHEMA, Schema, to_seconds

__all__ = ["signup_burst"]

_HOUR = 3600.0
_DAY = 86_400.0


def signup_burst(
    df: pd.DataFrame,
    schema: Schema = DEFAULT_SCHEMA,
    *,
    event_type: str = "signup",
    window_hours: float = 24.0,
    baseline_days: float = 30.0,
    warmup_days: float = 14.0,
    type_column: str = "event_type",
) -> pd.DataFrame:
    """Registry-wide sign-up pace at each sign-up row, strictly before it.

    Columns, aligned to ``df.index``:

    * ``signup_cnt``: sign-ups in the ``window_hours`` before this row's time (the row itself and equal times excluded);
    * ``signup_burst_ratio``: that count plus one, over the usual count for a window of that length plus one, where
      "usual" is the pace over the ``baseline_days`` before the window.

    Both are NaN on rows that are not ``event_type`` and on rows in the first ``warmup_days`` of the table, where there is
    no baseline yet. Row order does not matter, and nothing at or after a row's time changes its values.
    """
    if type_column not in df.columns:
        raise KeyError(f"{type_column!r} column is required")
    t = to_seconds(df[schema.time])
    is_s = (df[type_column].astype(str) == event_type).to_numpy()
    out = pd.DataFrame(np.nan, index=df.index, columns=["signup_cnt", "signup_burst_ratio"])
    if not is_s.any():
        return out
    st = np.sort(t[is_s])
    w, b = window_hours * _HOUR, baseline_days * _DAY
    if b <= w:
        raise ValueError("baseline_days must be longer than the window")
    tt = t[is_s]
    hi = np.searchsorted(st, tt, side="left")  # sign-ups strictly before t
    lo = np.searchsorted(st, tt - w, side="left")
    lo_b = np.searchsorted(st, tt - b, side="left")
    cnt = (hi - lo).astype(float)
    base_n = (lo - lo_b).astype(float)
    usual = base_n * (w / (b - w))
    ratio = (cnt + 1.0) / (usual + 1.0)
    warm = (tt - float(t.min())) < warmup_days * _DAY
    cnt[warm] = np.nan
    ratio[warm] = np.nan
    out.loc[is_s, "signup_cnt"] = cnt
    out.loc[is_s, "signup_burst_ratio"] = ratio
    return out
