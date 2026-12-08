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
    """How early cases are alerted: hours to the first alert, and the share of cases alerted in time.

    Returns ``median_hours`` and ``p90_hours`` (hours from a case's first fraud event to its first alert, over the cases
    alerted at all; 0 means the first event itself), ``share_alerted``, ``share_within_1h``, ``share_within_24h`` and
    ``share_before_exit`` (shares of ALL cases, unalerted cases count as misses). A case is alerted before its exit when its
    first alert comes strictly before its last fraud event, or when it has a single event and that event is alerted.
    """
    d = _cases(df, alerts, schema)
    nan = float("nan")
    if d.empty:
        keys = ("median_hours", "p90_hours", "share_alerted", "share_within_1h", "share_within_24h", "share_before_exit")
        return {k: nan for k in keys}
    g = d.groupby("case")["t"]
    first, last = g.min(), g.max()
    first_alert = d[d["alert"]].groupby("case")["t"].min()
    lag = (first_alert - first.loc[first_alert.index]) / 3600.0
    n = len(first)
    before_exit = _before_exit(first, last, first_alert)
    return {
        "median_hours": float(lag.median()) if len(lag) else nan,
        "p90_hours": float(lag.quantile(0.9)) if len(lag) else nan,
        "share_alerted": float(len(first_alert) / n),
        "share_within_1h": float((lag <= 1.0).sum() / n),
        "share_within_24h": float((lag <= 24.0).sum() / n),
        "share_before_exit": float(before_exit.sum() / n),
    }


def _before_exit(first: pd.Series, last: pd.Series, first_alert: pd.Series) -> pd.Series:
    """Per case: was the first alert before the money finished leaving (strictly before the last fraud event)?"""
    fa = first_alert.reindex(first.index)
    single = (last == first) & fa.notna()
    return ((fa < last) | single).fillna(False).astype(bool)


def dollars_prevented_before_exit(df: pd.DataFrame, alerts: ArrayLike, *, schema: Schema = DEFAULT_SCHEMA) -> float:
    """Share of fraud loss (``loss_usd``) in cases that were alerted before their exit.

    The exit is the case's last fraud event (the last mule hop, the last probe). A case counts as stoppable when its first
    alert comes strictly before that event (or it has one event and that event is alerted); a case never alerted, or alerted
    only on its last event, prevents nothing. The loss is the victim payment counted once, whichever hop carries it, so for an
    app-scam chain the metric asks whether the team alerted while money was still moving through the mules. Call it on whole
    cases only (``same_test_splits`` samples by case). NaN when there is no fraud loss.
    """
    d = _cases(df, alerts, schema)
    total = float(d["loss"].sum())
    if d.empty or total <= 0:
        return float("nan")
    g = d.groupby("case")["t"]
    first, last = g.min(), g.max()
    first_alert = d[d["alert"]].groupby("case")["t"].min()
    ok = _before_exit(first, last, first_alert)
    loss = d.groupby("case")["loss"].sum()
    return float(loss[ok].sum() / total)
