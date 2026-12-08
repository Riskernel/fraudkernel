"""Bring-your-own-file (BYOF) local loaders for Feedzai Bank Account Fraud (BAF) and IEEE-CIS datasets.

Neither dataset is registered in :func:`fraudkernel.data.list_datasets` because ``data.registry`` lists only datasets
whose upstream terms unambiguously allow commercial redistribution without extra approval. When a user holds a local
copy downloaded directly from the publisher, these loaders map it onto :data:`fraudkernel.data.STANDARD_COLUMNS`
without redistributing any data bytes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .errors import PathNotFound, SchemaMismatch
from .loaders import TIME_ANCHOR, _assemble, _codes, _flag, _require

__all__ = ["LOCAL_LOADERS", "load_baf", "load_ieee_cis", "load_local_research_dataset"]

_SECONDS_PER_MONTH = 30 * 86_400.0


def _read_csv_or_parquet(path: Path, nrows: int | None) -> pd.DataFrame:
    if not path.is_file():
        raise PathNotFound(f"local dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        return df.iloc[:nrows].copy() if nrows is not None else df
    return pd.read_csv(path, nrows=nrows)


def load_baf(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Load a local Feedzai Bank Account Fraud (NeurIPS 2022) CSV or Parquet file onto ``STANDARD_COLUMNS``.

    Maps ``month`` (0..7) onto chronological timestamps anchored at :data:`TIME_ANCHOR` with deterministic within-month
    spacing preserving row order, ``proposed_credit_limit`` (or ``0.0`` if absent) to ``amount``, unique row-level
    ``account_id``, and ``fraud_bool`` to ``is_fraud`` (0/1). Preserves demographic and drift columns for slice audits.
    """
    p = Path(path)
    df = _read_csv_or_parquet(p, nrows)
    _require(df, ["fraud_bool", "month"], "baf")

    month = pd.to_numeric(df["month"], errors="coerce")
    if month.isna().any():
        raise SchemaMismatch("baf: month column contains non-numeric or missing values")
    m_arr = month.to_numpy("float64")
    # Deterministic intra-month spacing so timestamps increase monotonically within each month bucket.
    n = len(df)
    pos_in_month = df.groupby("month", sort=False).cumcount().to_numpy("float64")
    cnt_in_month = df.groupby("month", sort=False)["month"].transform("count").to_numpy("float64")
    frac = pos_in_month / np.maximum(cnt_in_month, 1.0)
    seconds = (m_arr + frac) * _SECONDS_PER_MONTH

    if "proposed_credit_limit" in df.columns:
        amount = pd.to_numeric(df["proposed_credit_limit"], errors="coerce").fillna(0.0).clip(lower=0.0).astype("float64")
    else:
        amount = pd.Series(np.zeros(n, dtype="float64"), index=df.index)

    std = {
        "event_time": TIME_ANCHOR + pd.to_timedelta(seconds, unit="s"),
        "account_id": np.arange(n, dtype="int64"),
        "counterparty_id": np.full(n, -1, dtype="int64"),
        "counterparty_type": "none",
        "amount": amount,
        "is_fraud": _flag(df["fraud_bool"]),
    }
    rest = df.drop(columns=["fraud_bool"])
    out = _assemble(std, rest)
    out.attrs.update(
        dataset="baf",
        licence="Upstream Feedzai BAF dataset terms (user-supplied local file; not redistributed)",
        generated=True,
        source_path=str(p),
    )
    return out


def load_ieee_cis(
    path: str | Path,
    *,
    identity_path: str | Path | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load a local IEEE-CIS ``train_transaction.csv`` (with optional ``train_identity.csv``) onto ``STANDARD_COLUMNS``.

    Maps ``TransactionDT`` (seconds offset) to ``event_time`` anchored at :data:`TIME_ANCHOR`, ``card1`` (or
    ``TransactionID`` fallback) to ``account_id``, ``addr1`` / ``P_emaildomain`` to ``counterparty_id`` when present,
    ``TransactionAmt`` to ``amount`` and ``isFraud`` to ``is_fraud`` (0/1).
    """
    tx_path = Path(path)
    tx = _read_csv_or_parquet(tx_path, nrows)
    _require(tx, ["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"], "ieee_cis")

    if identity_path is not None:
        id_df = _read_csv_or_parquet(Path(identity_path), None)
        _require(id_df, ["TransactionID"], "ieee_cis_identity")
        tx = tx.merge(id_df, on="TransactionID", how="left", suffixes=("", "_id"))

    dt_sec = pd.to_numeric(tx["TransactionDT"], errors="coerce")
    if dt_sec.isna().any():
        raise SchemaMismatch("ieee_cis: TransactionDT contains non-numeric or missing values")

    if "card1" in tx.columns and bool(tx["card1"].notna().any()):
        acct_src = tx["card1"].fillna(-1).astype(str)
        acct = _codes(acct_src)[0]
        acct = np.where(tx["card1"].isna().to_numpy(), -1, acct).astype("int64")
    else:
        acct = pd.to_numeric(tx["TransactionID"], errors="coerce").fillna(-1).to_numpy("int64")

    if "P_emaildomain" in tx.columns and bool(tx["P_emaildomain"].notna().any()):
        cp_raw = tx["P_emaildomain"].fillna("__missing__").astype(str)
        cp = _codes(cp_raw)[0]
        cp = np.where(tx["P_emaildomain"].isna().to_numpy(), -1, cp).astype("int64")
        cp_type: Any = np.where(cp >= 0, "merchant", "none")
    elif "addr1" in tx.columns and bool(tx["addr1"].notna().any()):
        cp_raw = tx["addr1"].fillna(-1).astype(str)
        cp = _codes(cp_raw)[0]
        cp = np.where(tx["addr1"].isna().to_numpy(), -1, cp).astype("int64")
        cp_type = np.where(cp >= 0, "merchant", "none")
    else:
        cp = np.full(len(tx), -1, dtype="int64")
        cp_type = "none"

    std = {
        "event_time": TIME_ANCHOR + pd.to_timedelta(dt_sec, unit="s"),
        "account_id": acct,
        "counterparty_id": cp,
        "counterparty_type": cp_type,
        "amount": pd.to_numeric(tx["TransactionAmt"], errors="coerce").fillna(0.0).clip(lower=0.0).astype("float64"),
        "is_fraud": _flag(tx["isFraud"]),
    }
    rest = tx.drop(columns=["TransactionAmt", "isFraud"])
    out = _assemble(std, rest)
    out.attrs.update(
        dataset="ieee_cis",
        licence="Upstream Kaggle IEEE-CIS competition terms (user-supplied local file; not redistributed)",
        generated=False,
        source_path=str(tx_path),
    )
    return out


LOCAL_LOADERS: dict[str, Callable[..., pd.DataFrame]] = {
    "baf": load_baf,
    "ieee_cis": load_ieee_cis,
}


def load_local_research_dataset(
    name: str,
    path: str | Path,
    *,
    identity_path: str | Path | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Dispatch a local research dataset loader (``'baf'`` or ``'ieee_cis'``) on a user-supplied file."""
    if name == "baf":
        return load_baf(path, nrows=nrows)
    if name == "ieee_cis":
        return load_ieee_cis(path, identity_path=identity_path, nrows=nrows)
    raise SchemaMismatch(f"unknown local research dataset {name!r}; choose from {sorted(LOCAL_LOADERS)}")
