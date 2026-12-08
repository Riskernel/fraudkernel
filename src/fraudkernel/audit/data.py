"""Load and validate the table a user hands to ``fraudkernel audit``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MIN_ROWS = 50


class AuditInputError(ValueError):
    """The input file cannot be audited; the message says what to change."""


@dataclass(frozen=True)
class Columns:
    """Names of the columns in the user's file. ``label_time``, ``amount``, ``slice_col`` and ``compare_score`` are optional."""

    score: str = "score"
    label: str = "is_fraud"
    time: str = "event_time"
    label_time: str | None = "label_time"
    amount: str | None = "amount"
    slice_col: str | None = None
    compare_score: str | None = None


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
    slices: np.ndarray | None = None
    slice_name: str | None = None
    compare_score: np.ndarray | None = None
    compare_name: str | None = None


def _flatten_audit_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalise one JSONL line, supporting both flat tables and nested ``guardkernel`` audit traces."""
    prop = rec.get("proposal")
    dec = rec.get("decision")
    if isinstance(prop, dict) and isinstance(dec, dict):
        raw_meta = prop.get("metadata")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        label = rec.get("is_fraud")
        if label is None:
            label = rec.get("label")
        if label is None:
            label = meta.get("is_fraud", meta.get("label"))
        row: dict[str, Any] = {
            "event_time": rec.get("timestamp") or prop.get("timestamp"),
            "score": dec.get("risk_score"),
            "amount": prop.get("amount"),
            "is_fraud": label,
            "action": dec.get("action"),
            "tool_name": prop.get("tool_name"),
            "currency": prop.get("currency"),
            "destination_corridor": prop.get("destination_corridor"),
            "account_id": prop.get("account_id"),
            "payee_id": prop.get("payee_id"),
            "scenario_id": rec.get("scenario_id", meta.get("scenario_id")),
        }
        if "label_time" in rec:
            row["label_time"] = rec["label_time"]
        return row
    out = dict(rec)
    if "is_fraud" not in out and "label" in out:
        out["is_fraud"] = out["label"]
    return out


def _read_jsonl(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            text = raw.strip()
            if not text:
                continue
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError(f"line {line_no} is not a JSON object")
            rows.append(_flatten_audit_record(obj))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _normalize_label_alias(df: pd.DataFrame) -> pd.DataFrame:
    """Alias ``label`` to ``is_fraud`` when ``is_fraud`` is absent so CSV/Parquet/JSONL exports ingest uniformly."""
    if "is_fraud" not in df.columns and "label" in df.columns:
        out = df.copy()
        out["is_fraud"] = out["label"]
        return out
    return df


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a Parquet, CSV or JSONL file (including ``guardkernel`` JSONL audit traces) by extension."""
    p = Path(path)
    if not p.exists():
        raise AuditInputError(f"file not found: {p}")
    suffix = p.suffix.lower()
    try:
        if suffix == ".parquet":
            return _normalize_label_alias(pd.read_parquet(p))
        if suffix in (".csv", ".gz"):
            return _normalize_label_alias(pd.read_csv(p))
        if suffix in (".jsonl", ".ndjson"):
            return _normalize_label_alias(_read_jsonl(p))
    except Exception as exc:  # unreadable file: report, do not crash with a traceback
        raise AuditInputError(f"could not read {p}: {exc}") from exc
    raise AuditInputError(f"unsupported file type '{suffix}': use .parquet, .csv or .jsonl")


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
    label_col = cols.label
    if label_col == Columns().label and label_col not in df.columns and "label" in df.columns:
        label_col = "label"
    required = [cols.score, label_col, cols.time]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise AuditInputError(
            f"missing column(s) {missing}. Found: {list(df.columns)}. Point to yours with --score, --label, --time."
        )
    notes: list[str] = []
    score = pd.to_numeric(df[cols.score], errors="coerce").to_numpy("float64")
    t = _seconds(df[cols.time], cols.time)
    yf = _labels(df[label_col], label_col)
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
    slices = None
    slice_name = None
    if cols.slice_col:
        if cols.slice_col not in df.columns:
            raise AuditInputError(f"slice column '{cols.slice_col}' not found")
        raw_sl = df[cols.slice_col]
        slices = np.array(["(missing)" if pd.isna(v) else str(v) for v in raw_sl], dtype=object)
        slice_name = cols.slice_col
    compare_score = None
    compare_name = None
    if cols.compare_score:
        if cols.compare_score not in df.columns:
            raise AuditInputError(f"comparison score column '{cols.compare_score}' not found")
        compare_score = pd.to_numeric(df[cols.compare_score], errors="coerce").to_numpy("float64")
        compare_name = cols.compare_score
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
    if compare_score is not None:
        keep &= np.isfinite(compare_score)
    dropped = int((~keep).sum()) - (n_unl if unlabelled == "drop" else 0)
    if dropped > 0:
        notes.append(f"{dropped:,} rows dropped for a missing or non-numeric score, time or amount.")
    if keep.sum() < MIN_ROWS:
        raise AuditInputError(f"only {int(keep.sum())} usable rows; an audit needs at least {MIN_ROWS}")
    t, y, score = t[keep], yf[keep].astype(bool), score[keep]
    amount = amount[keep] if amount is not None else None
    label_t = label_t[keep] if label_t is not None else None
    slices = slices[keep] if slices is not None else None
    compare_score = compare_score[keep] if compare_score is not None else None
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
        None if slices is None else slices[order], slice_name,
        None if compare_score is None else compare_score[order], compare_name,
    )  # fmt: skip
