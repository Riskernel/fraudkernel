"""Audit-date sampling for sign-up tables (episode 003).

Everything here reads events AFTER the sign-up on purpose: did this account ever do anything? That is a question an auditor
asks on one date about a finished table. It is not point-in-time, so it lives in the evaluation layer, outside
:mod:`fraudkernel.features`, and no detector, feature builder or serving path imports it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema, to_seconds

__all__ = ["existence_sample"]

_DAY = 86_400.0


def existence_sample(
    df: pd.DataFrame,
    n: int,
    *,
    seed: int = 0,
    rows: np.ndarray | None = None,
    as_of: pd.Timestamp | None = None,
    grace_days: float = 30.0,
    schema: Schema = DEFAULT_SCHEMA,
    type_column: str = "event_type",
    signup_type: str = "signup",
) -> pd.DataFrame:
    """Audit-date check: draw ``n`` sign-ups and check whether each account ever did anything else by ``as_of``.

    Returns one row per sampled account: ``account_id``, ``signup_time`` and ``dormant`` (True when no event other than a sign-up
    exists for the account up to ``as_of``). Only sign-ups at least ``grace_days`` before ``as_of`` can be judged, so younger ones
    are skipped. ``rows`` optionally restricts the draw to a boolean mask over ``df`` (for example the rows a burst rule flagged).
    ``as_of`` defaults to the last event in the table. This reads events after the sign-up, so it is an audit statistic and
    never a model input.
    """
    t = to_seconds(df[schema.time])
    cut = float(t.max()) if as_of is None else float(pd.Timestamp(as_of).value) / 1e9
    acct = df["account_id"].to_numpy()
    is_signup = (df[type_column].astype(str) == signup_type).to_numpy()
    ok = is_signup & (t <= cut - grace_days * _DAY)
    if rows is not None:
        ok &= np.asarray(rows, dtype=bool)
    cand = np.flatnonzero(ok)
    if cand.size == 0:
        return pd.DataFrame({"account_id": [], "signup_time": [], "dormant": []})
    pick = np.random.default_rng(seed).choice(cand, size=min(n, cand.size), replace=False)
    seen = np.unique(acct[~is_signup & (t <= cut)])
    return pd.DataFrame(
        {
            "account_id": acct[pick],
            "signup_time": df[schema.time].to_numpy()[pick],
            "dormant": ~np.isin(acct[pick], seen),
        }
    )
