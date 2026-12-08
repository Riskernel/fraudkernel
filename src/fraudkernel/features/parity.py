"""Batch-versus-incremental parity: replay a frame through the live engine and compare it with the training engine.

This is a training and serving check: the features a model is trained on must be the features it is served.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .incremental import IncrementalFeatureEngine
from .schema import DEFAULT_SCHEMA, Schema, to_seconds
from .spec import FeatureSpec, batch_features

__all__ = ["ParityReport", "check_parity", "replay_features"]

_SUM_COLUMNS = ("_amt_",)  # amount sums: float addition order differs between the engines
_TOLERANT_SUFFIXES = ("_amt_ratio",)


@dataclass(frozen=True)
class ParityReport:
    """Result of :func:`check_parity`. ``ok`` is true when every column agrees; ``mismatches`` counts bad rows per column."""

    ok: bool
    n_rows: int
    n_columns: int
    max_abs_diff: float
    worst_column: str | None
    mismatches: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        """One line for a log or a test failure message."""
        if self.ok:
            return f"parity ok: {self.n_rows} rows x {self.n_columns} columns, max abs diff {self.max_abs_diff:.3g}"
        bad = ", ".join(f"{c}: {n}" for c, n in sorted(self.mismatches.items()))
        return f"parity FAILED on {len(self.mismatches)} column(s) ({bad}); worst {self.worst_column}"


def replay_features(df: pd.DataFrame, spec: FeatureSpec, *, schema: Schema = DEFAULT_SCHEMA) -> pd.DataFrame:
    """Feed ``df`` to the incremental engine as a live stream and return its features aligned to ``df.index``.

    Events go in time order. A fraud label is registered when its arrival time passes, so an event never sees a label that
    had not arrived: before each event, every label that arrived at or before the previous event time is fed in.
    """
    engine = IncrementalFeatureEngine(spec, schema=schema)
    t = to_seconds(df[schema.time])
    order = np.argsort(t, kind="stable")
    labels: list[tuple[float, int, float]] = []
    if spec.use_labels:
        obs = df[schema.observed].to_numpy("float64")
        lt = to_seconds(df[schema.label_time])
        labels = sorted((float(lt[i]), int(i), float(obs[i])) for i in np.flatnonzero((obs == 1.0) & np.isfinite(lt)))
    ents = {e: df[e].to_numpy() for e in spec.entities}
    records = df.to_dict("records")
    rows: dict[int, dict[str, float]] = {}
    nxt = 0
    for i in order:
        while nxt < len(labels) and labels[nxt][0] < t[i]:  # arrived strictly before this event
            _, j, lab = labels[nxt]
            engine.observe_label(None, lab, labels[nxt][0], entities={e: ents[e][j] for e in spec.entities})
            nxt += 1
        rows[int(i)] = engine.process(records[int(i)])
    out = pd.DataFrame([rows[i] for i in range(len(df))], columns=spec.columns)
    out.index = df.index
    return out


def check_parity(
    df: pd.DataFrame,
    spec: FeatureSpec | None = None,
    *,
    schema: Schema = DEFAULT_SCHEMA,
    rtol: float = 1e-9,
    atol: float = 1e-6,
) -> ParityReport:
    """Compare the batch table with the replayed incremental table for ``df``.

    Counts, times, one-hot columns and ids match exactly; dollar sums and the amount ratio match to ``rtol`` and ``atol``
    (the two engines add floats in a different order). Missing values must sit in the same places.
    """
    spec = spec or FeatureSpec.from_frame(df, schema=schema)
    a = batch_features(df, spec, schema=schema)
    b = replay_features(df, spec, schema=schema)
    mism: dict[str, int] = {}
    max_diff, worst = 0.0, None
    for c in spec.columns:
        x, y = a[c].to_numpy("float64"), b[c].to_numpy("float64")
        nan_x, nan_y = np.isnan(x), np.isnan(y)
        both = ~nan_x & ~nan_y
        diff = np.abs(x[both] - y[both])
        tolerant = any(s in c for s in _SUM_COLUMNS) or c.endswith(_TOLERANT_SUFFIXES)
        bad_value = ~np.isclose(x[both], y[both], rtol=rtol, atol=atol) if tolerant else x[both] != y[both]
        n_bad = int((nan_x != nan_y).sum() + bad_value.sum())
        if n_bad:
            mism[c] = n_bad
        if diff.size and float(diff.max()) >= max_diff:
            max_diff, worst = float(diff.max()), c
    return ParityReport(not mism, len(df), len(spec.columns), max_diff, worst if mism or max_diff > 0 else None, mism)
