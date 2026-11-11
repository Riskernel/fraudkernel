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


def random_split(df: pd.DataFrame, test_size: float = 0.3, seed: int = 0, *, schema: Schema = DEFAULT_SCHEMA) -> Split:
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
    immature: str = "negative",
    maturity_days: float = 30.0,
    schema: Schema = DEFAULT_SCHEMA,
) -> Split:
    """Train on the past, test on the future, hide labels that had not arrived by the cutoff.

    * train = events with time < ``cutoff``; a training label is visible only if its
      arrival time (``label_time``) <= ``cutoff``, otherwise the event looks legitimate,
      exactly as an immature chargeback does on the day you retrain.
    * ``train_start`` (optional) drops older events from training, which gives a rolling window.
    * test = events with ``cutoff + gap <= time`` (and ``< test_end`` if given), scored
      against ground truth.
    * ``immature="negative"`` (default) keeps every training row, so a fraud whose label has not arrived looks
      legitimate. ``immature="exclude"`` drops the whole immature window: every training row younger than
      ``maturity_days`` before the cutoff, confirmed frauds included. This is the textbook protocol. Dropping only the young
      negatives and keeping the young confirmed frauds makes the last ``maturity_days`` of training 100% fraud, a time
      leak, so ``immature="drop_negatives"`` is kept only as a deprecated alias of ``"exclude"``.
    ``cutoff`` defaults to the ``train_frac`` quantile of event time.
    """
    if immature not in ("negative", "exclude", "drop_negatives"):
        raise ValueError("immature must be 'negative', 'exclude' or 'drop_negatives'")
    t = to_seconds(df[schema.time])
    if t.size == 0:
        raise ValueError("empty frame")
    if cutoff is None:
        cutoff = float(np.quantile(t, train_frac))
    train_mask = t < cutoff
    immature = "exclude" if immature == "drop_negatives" else immature
    young = np.zeros(t.shape, dtype=bool)
    if immature != "negative":
        window = min(maturity_days * 86400.0, 0.5 * (cutoff - float(t.min())))  # never more than half the history
        young = t >= cutoff - window
        if immature == "exclude":
            train_mask &= ~young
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


def _sample_test_units(
    df: pd.DataFrame, t: np.ndarray, final: np.ndarray, cutoff: float, share: float, rng: np.random.Generator, schema: Schema
) -> np.ndarray:
    """Test rows: whole fraud cases that start in the final period plus legitimate events, each unit kept with prob ``share``."""
    if schema.case not in df.columns:  # no case structure to protect: sample rows
        keep = rng.random(final.size) < share
        return final[keep] if keep.any() else final[:1]
    case = df[schema.case].to_numpy()
    first = pd.Series(t).groupby(case).min()  # first event time per case id (-1 holds every non-case row)
    c = case[final]
    is_case = c >= 0
    complete = np.ones(final.size, dtype=bool)
    complete[is_case] = first.reindex(c[is_case]).to_numpy() >= cutoff  # drop cases that began before the cutoff
    cases = np.unique(c[is_case & complete])
    chosen_cases = cases[rng.random(cases.size) < share]
    keep = np.where(is_case, np.isin(c, chosen_cases), rng.random(final.size) < share) & complete
    out = final[keep]
    return out if out.size else final[:1]


PROTOCOLS = ("honest_time", "honest_exclude", "matured_labels", "oracle", "naive_random")


def same_test_splits(
    df: pd.DataFrame,
    *,
    train_frac: float = 0.6,
    test_share: float = 0.5,
    seed: int = 0,
    maturity_days: float = 30.0,
    schema: Schema = DEFAULT_SCHEMA,
) -> dict[str, Split]:
    """Five training protocols scored on the SAME test rows, so only what training may see differs.

    The final period is every event at or after the cutoff (the ``train_frac`` quantile of time). The test set is a
    seeded random ``test_share`` of the final period's *units*: a whole fraud case (``case_id``) is one unit and a
    legitimate event is its own unit, so no fraud case is ever split between test and non-test. A case that starts
    before the cutoff and runs past it is not a test candidate (its later events are neither test nor honest training;
    they stay in the naive pool), so every case metric is computed on complete cases only. Every protocol is scored on
    the same test rows against ground truth. Training sizes: all protocols but ``honest_exclude`` train on the same
    number of rows (the size of the pre-cutoff window); ``honest_exclude`` trains on fewer, because it drops the
    whole immature window, so its gap to ``honest_time`` mixes in a smaller training set.

    * ``honest_time``: train on the past only, labels as known at the cutoff, unarrived labels look legitimate.
    * ``honest_exclude``: as above, but the whole immature window (every row younger than ``maturity_days`` before the
      cutoff, frauds and legitimate rows alike) is dropped from training, so its fraud rate stays normal.
    * ``matured_labels``: the same past rows with their final observed labels. The gap to ``honest_time`` is the
      cost of label delay alone.
    * ``oracle``: the same past rows labelled with ground truth. The gap to ``matured_labels`` is the cost of
      label noise and the unreviewed.
    * ``naive_random``: the ``creditcard.csv`` habit. A random sample of all rows outside the test set, which
      includes the rest of the final period (the future) with fully matured labels.
    """
    if not 0 < test_share <= 1:
        raise ValueError("test_share must be in (0, 1]")
    t = to_seconds(df[schema.time])
    if t.size < 10:
        raise ValueError("need at least 10 events")
    cutoff = float(np.quantile(t, train_frac))
    past = np.flatnonzero(t < cutoff)
    final = np.flatnonzero(t >= cutoff)
    if past.size == 0 or final.size == 0:
        raise ValueError("cutoff leaves an empty train or test set")
    rng = np.random.default_rng(seed)
    test_idx = _sample_test_units(df, t, final, cutoff, test_share, rng, schema)
    truth = df[schema.is_fraud].to_numpy().astype(int)
    y_final = _train_labels(df, schema)
    honest = honest_split(df, cutoff=cutoff, schema=schema)
    y_h = honest.y_train
    excl = honest_split(df, cutoff=cutoff, immature="exclude", maturity_days=maturity_days, schema=schema)
    pool = np.setdiff1d(np.arange(len(df)), test_idx)
    naive_idx = np.sort(rng.choice(pool, size=min(past.size, pool.size), replace=False))
    y_test = truth[test_idx]
    return {
        "honest_time": Split("honest_time", past, test_idx, y_h, y_test, cutoff),
        "honest_exclude": Split("honest_exclude", excl.train_idx, test_idx, excl.y_train, y_test, cutoff),
        "matured_labels": Split("matured_labels", past, test_idx, y_final[past], y_test, cutoff),
        "oracle": Split("oracle", past, test_idx, truth[past], y_test, cutoff),
        "naive_random": Split("naive_random", naive_idx, test_idx, y_final[naive_idx], y_test, cutoff),
    }
