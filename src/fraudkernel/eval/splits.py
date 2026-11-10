"""Train/test protocols: the naive random split versus the honest, label-maturity-aware split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema, to_seconds


@dataclass(frozen=True)
class Split:
    """Positional row indices plus the labels the model is allowed to see."""

    protocol: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    y_train: np.ndarray  # labels visible to training
    y_test: np.ndarray  # ground truth used only for scoring
    cutoff: float | None = None


def _train_labels(df: pd.DataFrame, schema: Schema) -> np.ndarray:
    """Final observed labels; missing (never reviewed or never arrived) counts as legitimate."""
    if schema.observed in df.columns:
        return df[schema.observed].fillna(0).to_numpy("float64").astype(int)
    return df[schema.is_fraud].to_numpy().astype(int)


def random_split(
    df: pd.DataFrame, test_size: float = 0.3, seed: int = 0, *, schema: Schema = DEFAULT_SCHEMA
) -> Split:
    """The creditcard.csv protocol: shuffle all events, train on the final labels of everyone.

    Training sees events from the test period and labels that, in real time, had not
    arrived yet. That is the leak the honest split removes.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    n = len(df)
    if n < 2:
        raise ValueError("need at least 2 events")
    perm = np.random.default_rng(seed).permutation(n)
    n_test = max(1, int(round(n * test_size)))
    test_idx, train_idx = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    y_final = _train_labels(df, schema)
    truth = df[schema.is_fraud].to_numpy().astype(int)
    return Split("naive_random", train_idx, test_idx, y_final[train_idx], truth[test_idx])


def honest_split(
    df: pd.DataFrame,
    cutoff: float | None = None,
    train_frac: float = 0.6,
    *,
    gap: float = 0.0,
    test_end: float | None = None,
    train_start: float | None = None,
    schema: Schema = DEFAULT_SCHEMA,
) -> Split:
    """Train on the past, test on the future, hide labels that had not arrived by the cutoff.

    * train = events with time < ``cutoff``; a training label is visible only if its
      arrival time (``label_time``) <= ``cutoff``, otherwise the event looks legitimate,
      exactly as an immature chargeback does on the day you retrain.
    * ``train_start`` (optional) drops older events from training, which gives a rolling window.
    * test = events with ``cutoff + gap <= time`` (and ``< test_end`` if given), scored
      against ground truth.
    ``cutoff`` defaults to the ``train_frac`` quantile of event time.
    """
    t = to_seconds(df[schema.time])
    if t.size == 0:
        raise ValueError("empty frame")
    if cutoff is None:
        cutoff = float(np.quantile(t, train_frac))
    train_mask = t < cutoff
    if train_start is not None:
        train_mask &= t >= train_start
    train_idx = np.flatnonzero(train_mask)
    test_mask = t >= cutoff + gap
    if test_end is not None:
        test_mask &= t < test_end
    test_idx = np.flatnonzero(test_mask)
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("cutoff leaves an empty train or test set")
    y = _train_labels(df, schema)
    if schema.label_time in df.columns:
        lt = to_seconds(df[schema.label_time])
        visible = np.isfinite(lt) & (lt <= cutoff)
        y = np.where(visible, y, 0)
    truth = df[schema.is_fraud].to_numpy().astype(int)
    return Split("honest_time", train_idx, test_idx, y[train_idx], truth[test_idx], cutoff)
