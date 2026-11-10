"""Case-level metrics: judged on fraud *cases* caught, how early, and how much money was still stoppable.

Event recall counts every probe of a card-testing burst or every hop of a mule chain as its own success. A fraud team
is judged on cases: did we alert on the case at all, how long after the first fraud event, and how many of the
case's dollars had not yet left. All functions take the event frame (``case_id``, ``event_time``, ``loss_usd``)
and a boolean ``alerts`` mask aligned to its rows, for example :func:`fraudkernel.eval.alert_mask` of a score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema, to_seconds


def _cases(df: pd.DataFrame, alerts: ArrayLike, schema: Schema) -> pd.DataFrame:
    a = np.asarray(alerts, dtype=bool)
    if a.shape[0] != len(df):
        raise ValueError("alerts must have one entry per row of df")
    d = pd.DataFrame({"case": df[schema.case].to_numpy(), "t": to_seconds(df[schema.time]), "alert": a})
    if schema.loss in df.columns:
        d["loss"] = df[schema.loss].to_numpy("float64")
    else:
        d["loss"] = df[schema.amount].to_numpy("float64")
    return d[d["case"] >= 0].sort_values(["case", "t"], kind="stable")


def case_recall(df: pd.DataFrame, alerts: ArrayLike, *, schema: Schema = DEFAULT_SCHEMA) -> float:
    """Share of fraud cases with at least one alerted event. NaN when the frame has no fraud case."""
    d = _cases(df, alerts, schema)
    if d.empty:
        return float("nan")
    return float(d.groupby("case")["alert"].any().mean())


def time_to_first_alert(df: pd.DataFrame, alerts: ArrayLike, *, schema: Schema = DEFAULT_SCHEMA) -> dict[str, float]:
    """Hours from a case's first fraud event to its first alert, over the cases that were alerted at all.

    Returns ``median_hours``, ``p90_hours`` and ``share_alerted``. The first alert may be the first event
    itself (0 hours). Unalerted cases are counted in ``share_alerted``, not in the hours.
    """
    d = _cases(df, alerts, schema)
    if d.empty:
        return {"median_hours": float("nan"), "p90_hours": float("nan"), "share_alerted": float("nan")}
    g = d.groupby("case")
    first = g["t"].min()
    first_alert = d[d["alert"]].groupby("case")["t"].min()
    lag = (first_alert - first.loc[first_alert.index]) / 3600.0
    return {
        "median_hours": float(lag.median()) if len(lag) else float("nan"),
        "p90_hours": float(lag.quantile(0.9)) if len(lag) else float("nan"),
        "share_alerted": float(len(first_alert) / len(first)),
    }


def dollars_prevented_before_exit(df: pd.DataFrame, alerts: ArrayLike, *, schema: Schema = DEFAULT_SCHEMA) -> float:
    """Share of fraud loss that happens strictly after the case's first alert (money that was still stoppable).

    Uses ``loss_usd`` (the victim payment counted once, not every mule hop). A case that is never alerted prevents
    nothing. NaN when there is no fraud loss.
    """
    d = _cases(df, alerts, schema)
    total = float(d["loss"].sum())
    if d.empty or total <= 0:
        return float("nan")
    first_alert = d[d["alert"]].groupby("case")["t"].min()
    fa = d["case"].map(first_alert)
    after = d["t"] > fa
    return float(d.loc[after.fillna(False), "loss"].sum() / total)
