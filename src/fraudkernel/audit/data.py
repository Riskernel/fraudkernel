"""Load and validate the table a user hands to ``fraudkernel audit``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ROWS = 50


class AuditInputError(ValueError):
    """The input file cannot be audited; the message says what to change."""


@dataclass(frozen=True)
class Columns:
    """Names of the columns in the user's file. ``label_time`` and ``amount`` are optional."""

    score: str = "score"
    label: str = "is_fraud"
    time: str = "event_time"
    label_time: str | None = "label_time"
    amount: str | None = "amount"


@dataclass(frozen=True)
class AuditTable:
    """Validated, time-sorted arrays. ``t`` is event time in seconds; ``label_t`` is NaN where no label arrived."""

    t: np.ndarray
    y: np.ndarray  # bool
    score: np.ndarray
    amount: np.ndarray | None
    label_t: np.ndarray | None
    dropped_rows: int
    notes: tuple[str, ...]
    unlabelled: int = 0  # rows with no label in the file
    unlabelled_mode: str = "drop"  # what was done with them: drop or negative
    labelled_share: float = 1.0
    all_rows: int = 0  # rows in the file, before any were dropped: volume and queue size come from these
    all_days: float = 0.0  # time span of all rows with a timestamp, in days


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a Parquet or CSV file by extension."""
    p = Path(path)
    if not p.exists():
        raise AuditInputError(f"file not found: {p}")
    suffix = p.suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(p)
        if suffix in (".csv", ".gz"):
            return pd.read_csv(p)
    except Exception as exc:  # unreadable file: report, do not crash with a traceback
        raise AuditInputError(f"could not read {p}: {exc}") from exc
    raise AuditInputError(f"unsupported file type '{suffix}': use .parquet or .csv")


def _seconds(s: pd.Series, name: str) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy("float64")
    parsed = pd.to_datetime(s, errors="coerce", utc=True)
    bad = parsed.isna() & s.notna()
    if s.notna().any() and bad.sum() / s.notna().sum() > 0.5:
        raise AuditInputError(f"column '{name}' is neither numeric seconds nor parseable timestamps")
    out = parsed.astype("datetime64[ns, UTC]").astype("int64").to_numpy().astype("float64") / 1e9
    return np.where(parsed.isna().to_numpy(), np.nan, out)


def _labels(s: pd.Series, name: str) -> np.ndarray:
    """Labels as float64 with NaN for rows that have none (the production case: most events are never reviewed)."""
    raw = pd.to_numeric(s.astype("float64") if s.dtype == bool else s, errors="coerce")
    junk = raw.isna() & s.notna()
    if junk.any():
        raise AuditInputError(f"label column '{name}' has {int(junk.sum())} non-numeric values; use 0/1 (or leave empty)")
    v = raw.to_numpy("float64")
    if not set(np.unique(v[~np.isnan(v)])) <= {0.0, 1.0}:
        raise AuditInputError(f"label column '{name}' must contain only 0 and 1 (empty means no label)")
    return v


def prepare(df: pd.DataFrame, cols: Columns, unlabelled: str = "drop") -> AuditTable:
    """Validate ``df`` against ``cols`` and return sorted arrays. Raises :class:`AuditInputError`.

    Rows with no label are common in production. ``unlabelled="drop"`` (default) grades only labelled rows and says how
    many were dropped; ``"negative"`` counts them as legitimate, which is what a team does when it treats silence as
    good and is optimistic about missed fraud. Either way the report names the labelled share.
    """
    if unlabelled not in ("drop", "negative"):
        raise AuditInputError("--unlabelled must be 'drop' or 'negative'")
    if len(df) == 0:
        raise AuditInputError("the file has no rows")
    required = [cols.score, cols.label, cols.time]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise AuditInputError(
            f"missing column(s) {missing}. Found: {list(df.columns)}. Point to yours with --score, --label, --time."
        )
    notes: list[str] = []
    score = pd.to_numeric(df[cols.score], errors="coerce").to_numpy("float64")
    t = _seconds(df[cols.time], cols.time)
    yf = _labels(df[cols.label], cols.label)
    n_unl = int(np.isnan(yf).sum())
    if unlabelled == "negative":
        yf = np.where(np.isnan(yf), 0.0, yf)
    amount = None
    if cols.amount and cols.amount in df.columns:
        amount = pd.to_numeric(df[cols.amount], errors="coerce").to_numpy("float64")
    elif cols.amount and cols.amount != Columns().amount:
        raise AuditInputError(f"amount column '{cols.amount}' not found")
    label_t = None
    if cols.label_time and cols.label_time in df.columns:
        label_t = _seconds(df[cols.label_time], cols.label_time)
    elif cols.label_time and cols.label_time != Columns().label_time:
        raise AuditInputError(f"label-time column '{cols.label_time}' not found")
    all_days = float((np.nanmax(t) - np.nanmin(t)) / 86_400.0) if np.isfinite(t).any() else 0.0
    keep = np.isfinite(score) & np.isfinite(t) & ~np.isnan(yf)
    if unlabelled == "drop" and n_unl:
        notes.append(
            f"{n_unl:,} of {len(df):,} rows ({n_unl / len(df):.1%}) have no label and were dropped; every number below is graded "
            "on the labelled rows only. Labelled rows are usually the reviewed or disputed ones, so this is a selected sample: "
            "rerun with --unlabelled negative to count the rest as legitimate."
        )
    elif n_unl:
        notes.append(
            f"{n_unl:,} of {len(df):,} rows ({n_unl / len(df):.1%}) have no label and were counted as legitimate (--unlabelled negative)."
        )
    if amount is not None:
        keep &= np.isfinite(amount)
    dropped = int((~keep).sum()) - (n_unl if unlabelled == "drop" else 0)
    if dropped > 0:
        notes.append(f"{dropped:,} rows dropped for a missing or non-numeric score, time or amount.")
    if keep.sum() < MIN_ROWS:
        raise AuditInputError(f"only {int(keep.sum())} usable rows; an audit needs at least {MIN_ROWS}")
    t, y, score = t[keep], yf[keep].astype(bool), score[keep]
    amount = amount[keep] if amount is not None else None
    label_t = label_t[keep] if label_t is not None else None
    if not y.any():
        raise AuditInputError("no fraud rows (label == 1): nothing to measure")
    if y.all():
        raise AuditInputError("every row is labelled fraud: nothing to rank against")
    if np.ptp(score) == 0:
        raise AuditInputError("the score column is constant: nothing to rank")
    order = np.argsort(t, kind="stable")
    return AuditTable(
        t[order], y[order], score[order],
        None if amount is None else amount[order],
        None if label_t is None else label_t[order],
        max(dropped, 0), tuple(notes), n_unl, unlabelled, float(1 - n_unl / len(df)), len(df), all_days,
    )  # fmt: skip
