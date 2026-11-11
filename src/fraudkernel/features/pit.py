"""Point-in-time (PIT) rolling and velocity features.

Every feature for an event at time ``t`` is computed from events with time strictly
earlier than ``t`` and from labels whose *arrival* time is strictly earlier than
``t``. Nothing at or after ``t`` is read, so the features a model sees in training
are the features it would have had live. ``tests/ml/test_features_leakage.py``
proves it by rewriting the entire future and checking nothing moved.

Vectorised: one sort per entity column plus ``searchsorted``; no Python row loops.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .schema import DEFAULT_SCHEMA, Schema, to_seconds

DEFAULT_WINDOWS: dict[str, float] = {"1h": 3600.0, "24h": 86400.0, "7d": 7 * 86400.0}
_MAX_KEY = 2.0**52
TRAILING_WINDOW = 30 * 86400.0  # `E_n_prior` and `E_distinct_<O>` count over this trailing window, not since the world started


def _codes(col: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(col):  # ids use a negative sentinel (-1) for "no such entity"
        col = col.where(col >= 0)
    return pd.factorize(col, sort=False)[0].astype("int64")  # -1 for missing


def _group_stats(code, t, amt, t0, span, windows, cumulative=False):
    """Per-row prior-event stats within each entity group (strictly earlier events only)."""
    out: dict[str, np.ndarray] = {}
    key = code.astype("float64") * span + (t - t0)
    if key.size and key.max() >= _MAX_KEY:
        raise ValueError("time range x entity count too large for exact float64 keys")
    order = np.argsort(key, kind="stable")
    ks, ts = key[order], t[order]
    csum = np.concatenate([[0.0], np.cumsum(amt[order])])
    hi = np.searchsorted(ks, key, side="left")
    start = np.searchsorted(ks, code.astype("float64") * span, side="left")
    n_prior = hi - start  # all-time prior events: used by the ratio features below, never exposed as a column
    lo_trail = np.searchsorted(ks, key - TRAILING_WINDOW, side="left")
    # trailing 30 days only, so it does not drift with world time (``cumulative=True`` is the legacy count since world start)
    out["n_prior"] = (n_prior if cumulative else hi - lo_trail).astype("float64")
    out["secs_since_prev"] = np.where(n_prior > 0, t - ts[np.maximum(hi - 1, 0)], np.nan)
    tot = csum[hi] - csum[start]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_prior = np.where(n_prior > 0, tot / np.maximum(n_prior, 1), np.nan)
        out["amt_ratio"] = np.where(mean_prior > 0, amt / mean_prior, np.nan)
    for name, w in windows.items():
        lo = np.searchsorted(ks, key - w, side="left")
        out[f"cnt_{name}"] = (hi - lo).astype("float64")
        out[f"amt_{name}"] = csum[hi] - csum[lo]
    return out


KNOWN_FRAUD_WINDOW = 30 * 86400.0  # trailing window over label ARRIVAL time, so the feature does not drift with world time


def _known_fraud(code, t, t0, obs, ltime, window=KNOWN_FRAUD_WINDOW):
    """Count of this entity's events labelled fraud whose label arrived in ``[t - window, t)``.

    A count since the start of the world grows with time: test rows (later) carry far more of it than train rows, so a
    model learns cut points that mean something else at test time. A trailing window over label arrival is stationary
    once the first ``window`` has passed. The upper bound stays strict: a label that arrives at or after ``t`` is never read.
    """
    ok = (obs == 1) & np.isfinite(ltime)
    span = max(ltime[ok].max() if ok.any() else 0.0, t.max()) - t0 + window + 1.0
    lkey = np.sort(code[ok].astype("float64") * span + (ltime[ok] - t0))
    base = code.astype("float64") * span
    hi = np.searchsorted(lkey, base + (t - t0), side="left")
    lo = np.searchsorted(lkey, base + np.maximum(t - t0 - window, -1.0), side="left")
    return (hi - lo).astype("float64")


def _distinct_other(code_e, code_o, t, t0, span):
    """Distinct ``o`` seen with entity ``e`` strictly before ``t``, since the world started.

    Used by the Algogen™ feature grammar's ``all`` window. The ``E_distinct_<O>`` columns use ``_distinct_trailing``.
    """
    valid = (code_e >= 0) & (code_o >= 0)
    first = (
        pd.DataFrame({"e": code_e[valid], "o": code_o[valid], "t": t[valid]})
        .groupby(["e", "o"], sort=False)["t"]
        .min()
        .reset_index()
    )
    fkey = np.sort(first["e"].to_numpy("float64") * span + (first["t"].to_numpy() - t0))
    base = np.where(code_e >= 0, code_e, 0).astype("float64") * span
    hi = np.searchsorted(fkey, base + (t - t0), side="left")
    return (hi - np.searchsorted(fkey, base, side="left")).astype("float64")


def _distinct_trailing(code_e, code_o, t, t0, span, window=TRAILING_WINDOW):
    """Distinct ``o`` seen with entity ``e`` in ``[t - window, t)`` (e.g. accounts per device in the last 30 days).

    Exact and vectorised. Each event ``x`` of pair ``(e, o)`` is the first of its pair inside the window of every query
    time ``q`` with ``max(t_x, p_x + window) < q <= t_x + window`` (``p_x`` is the previous event of the same pair, or
    minus infinity). So the distinct count at ``q`` is the number of such intervals of entity ``e`` that contain ``q``,
    which is two ``searchsorted`` calls over the sorted interval starts and ends. The upper bound is strict: an event at
    or after ``q`` is never counted, so nothing from the future leaks in.
    """
    valid = (code_e >= 0) & (code_o >= 0)
    e, o, tv = code_e[valid], code_o[valid], t[valid] - t0
    base = np.where(code_e >= 0, code_e, 0).astype("float64") * span
    q = base + (t - t0)
    if not len(e):
        return np.zeros(len(t))
    order = np.lexsort((tv, o, e))
    e, o, tv = e[order], o[order], tv[order]
    same = np.concatenate([[False], (e[1:] == e[:-1]) & (o[1:] == o[:-1])])
    prev = np.concatenate([[-np.inf], tv[:-1]])
    prev = np.where(same, prev, -np.inf)
    start = np.maximum(tv, prev + window)
    end = tv + window
    ebase = e.astype("float64") * span
    skey, ekey = np.sort(ebase + start), np.sort(ebase + end)
    lo_e = np.searchsorted(ekey, q, side="left")  # intervals ending before q
    lo_s = np.searchsorted(skey, q, side="left")  # intervals starting before q
    return (lo_s - lo_e).astype("float64")


def build_features(
    df: pd.DataFrame,
    entities: list[str] | None = None,
    windows: dict[str, float] | None = None,
    *,
    schema: Schema = DEFAULT_SCHEMA,
    use_labels: bool = True,
    pair_features: bool = True,
    include_raw: bool = False,
    cumulative_counts: bool = False,
) -> pd.DataFrame:
    """Return a point-in-time feature table aligned to ``df.index``.

    ``df`` may be in any row order. Columns: ``amount``, ``log_amount``, ``hour``, one-hot
    ``rail_<name>``, and per entity ``E``: ``E_cnt_<w>`` and ``E_amt_<w>`` (prior events and
    dollars in each trailing window), ``E_n_prior`` (the
    entity's events in the trailing 30 days), ``E_secs_since_prev``, ``E_amt_ratio`` (amount over the entity's prior
    mean), ``E_known_fraud`` (fraud labels that arrived in the trailing 30 days) and ``E_distinct_<O>`` (distinct other
    entities seen with ``E`` in the trailing 30 days). The names ``n_prior`` and ``distinct`` are historical: both were
    counts since the world started, which grew with world time (test rows carried about 2.6x the train values), so they
    are now trailing 30-day counts like ``known_fraud``. Both windows are ``[t - 30 days, t)``: strictly before ``t``,
    nothing at or after it.

    ``include_raw=True`` also passes through the observable raw columns when present (``geo_km``, ``session_sec``,
    ``category``, ``legacy_score`` and the categorical ``event_type`` and ``counterparty_type`` as integer codes), never
    ground truth. A practitioner would feed these to the model; the default leaves them out.

    ``cumulative_counts=True`` restores the legacy ``E_n_prior`` and ``E_distinct_<O>`` counted since the world started. They
    drift with world time, so a model should not train on them across a time split; the flag exists only so the Algogen™
    recipes' recorded LLM responses (cassettes), whose prompts quote those columns' quantiles, keep replaying until they are
    re-recorded.
    """
    if len(df) == 0:
        raise ValueError("cannot build features for an empty frame")
    windows = windows or DEFAULT_WINDOWS
    entities = entities if entities is not None else schema.entity_columns(df)
    t = to_seconds(df[schema.time])
    if np.isnan(t).any():
        raise ValueError(f"{schema.time} has missing values")
    amt = df[schema.amount].to_numpy("float64")
    t0 = float(t.min())
    span = float(t.max() - t0 + max(*windows.values(), TRAILING_WINDOW, KNOWN_FRAUD_WINDOW) + 1.0)
    cols: dict[str, np.ndarray] = {
        "amount": amt,
        "log_amount": np.log1p(np.clip(amt, 0, None)),
        "hour": (t % 86400.0) // 3600.0,
    }
    if schema.rail in df.columns:
        rail = df[schema.rail].astype("string")
        for r in sorted(rail.dropna().unique()):
            cols[f"rail_{r}"] = (rail == r).to_numpy("float64")
    codes = {e: _codes(df[e]) for e in entities}
    have_labels = use_labels and schema.observed in df.columns and schema.label_time in df.columns
    obs = df[schema.observed].to_numpy("float64") if have_labels else None
    ltime = to_seconds(df[schema.label_time]) if have_labels else None
    for e, code in codes.items():
        c = np.where(code >= 0, code, 0)
        stats = _group_stats(c, t, amt, t0, span, windows, cumulative_counts)
        if have_labels:
            stats["known_fraud"] = _known_fraud(c, t, t0, np.where(code >= 0, obs, np.nan), ltime)  # pyright: ignore[reportArgumentType]
        for name, v in stats.items():
            cols[f"{e}_{name}"] = np.where(code >= 0, v, np.nan)
    if include_raw:
        for c in ("geo_km", "session_sec", "category", "legacy_score"):
            if c in df.columns:
                cols[c] = df[c].to_numpy("float64")
        for c in ("event_type", "counterparty_type"):
            if c in df.columns:
                cols[f"{c}_code"] = pd.Categorical(df[c]).codes.astype("float64")
    if pair_features:
        for e, o in itertools.permutations(entities, 2):
            v = (_distinct_other if cumulative_counts else _distinct_trailing)(codes[e], codes[o], t, t0, span)
            cols[f"{e}_distinct_{o}"] = np.where(codes[e] >= 0, v, np.nan)
    return pd.DataFrame(cols, index=df.index)
