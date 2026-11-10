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
    v = pd.to_numeric(s.astype("float64") if s.dtype == bool else s, errors="coerce")
    if v.isna().any():
        raise AuditInputError(f"label column '{name}' has {int(v.isna().sum())} missing or non-numeric values; use 0/1")
    if not set(np.unique(v.to_numpy())) <= {0.0, 1.0}:
        raise AuditInputError(f"label column '{name}' must contain only 0 and 1")
    return v.to_numpy().astype(bool)


def prepare(df: pd.DataFrame, cols: Columns) -> AuditTable:
    """Validate ``df`` against ``cols`` and return sorted arrays. Raises :class:`AuditInputError`."""
    if len(df) == 0:
        raise AuditInputError("the file has no rows")
    required = [cols.score, cols.label, cols.time]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise AuditInputError(
            f"missing column(s) {missing}. Found: {list(df.columns)[:20]}. Point to yours with --score, --label, --time."
        )
    notes: list[str] = []
    score = pd.to_numeric(df[cols.score], errors="coerce").to_numpy("float64")
    t = _seconds(df[cols.time], cols.time)
    y = _labels(df[cols.label], cols.label)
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
    keep = np.isfinite(score) & np.isfinite(t)
    if amount is not None:
        keep &= np.isfinite(amount)
    dropped = int((~keep).sum())
    if dropped:
        notes.append(f"{dropped:,} rows dropped for a missing or non-numeric score, time or amount.")
    if keep.sum() < MIN_ROWS:
        raise AuditInputError(f"only {int(keep.sum())} usable rows; an audit needs at least {MIN_ROWS}")
    t, y, score = t[keep], y[keep], score[keep]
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
        dropped, tuple(notes),
    )  # fmt: skip
