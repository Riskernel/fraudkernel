"""Per-dataset readers: each maps one source layout onto fraudkernel's event columns.

Every loader returns a frame sorted by ``event_time`` (stable) whose first columns are

``event_id`` (0..n-1 after sorting), ``event_time`` (datetime), ``account_id``, ``counterparty_id`` (integers; -1 means the source
has none), ``counterparty_type``, ``amount`` and the source label as the TRUTH column ``is_fraud`` (0/1, never
``observed_label``). The remaining source columns follow under their own names. The mapping per dataset is in docs/datasets.md.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.data.errors import SchemaMismatch

# Sources that publish only offsets (ULB seconds, PaySim hours) are anchored here. The date is arbitrary: only the
# ordering and the spacing of events carry meaning.
TIME_ANCHOR = pd.Timestamp("2000-01-01")

STANDARD_COLUMNS = ("event_id", "event_time", "account_id", "counterparty_id", "counterparty_type", "amount", "is_fraud")


def _require(df: pd.DataFrame, cols: list[str], dataset: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaMismatch(f"{dataset}: expected column(s) {missing} not found; the file has {list(df.columns)[:12]}")


def _assemble(std: dict[str, Any], rest: pd.DataFrame) -> pd.DataFrame:
    """Put the standard columns first, then the untouched source columns; sort by time; number the events."""
    out = pd.concat([pd.DataFrame(std, index=rest.index), rest], axis=1)
    out = out.sort_values("event_time", kind="stable").reset_index(drop=True)
    out.insert(0, "event_id", np.arange(len(out), dtype="int64"))
    return out


def _codes(*series: pd.Series) -> list[np.ndarray]:
    """Integer codes shared across the given series: equal values get equal codes (first-appearance order)."""
    both = pd.concat([s.astype(str) for s in series], ignore_index=True)
    codes = pd.factorize(both)[0].astype("int64")
    out, start = [], 0
    for s in series:
        out.append(codes[start : start + len(s)])
        start += len(s)
    return out


def _flag(values: pd.Series) -> np.ndarray:
    """A source label (0/1, '0'/'1', 'Yes'/'No', True/False) as int64 0/1."""
    text = values.astype(str).str.strip().str.strip("'\"").str.lower()
    return text.isin({"1", "1.0", "yes", "true", "y"}).to_numpy(dtype="int64")


def _read_many(files: list[Path], nrows: int | None, **kw: Any) -> pd.DataFrame:
    """Read CSV files in order until ``nrows`` rows are in hand (all rows when None)."""
    frames: list[pd.DataFrame] = []
    left = nrows
    for f in files:
        if left is not None and left <= 0:
            break
        part = pd.read_csv(f, nrows=left, **kw)
        frames.append(part)
        if left is not None:
            left -= len(part)
    if not frames:
        raise SchemaMismatch("no CSV files found")
    return pd.concat(frames, ignore_index=True)


def _csv_files(path: Path) -> list[Path]:
    return sorted(path.glob("*.csv")) + sorted(path.glob("*.zip")) if path.is_dir() else [path]


# ---------------------------------------------------------------------------------------------------------------- ULB


def _read_arff(path: Path, nrows: int | None) -> pd.DataFrame:
    names: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            low = line.strip().lower()
            if low.startswith("@attribute"):
                names.append(line.split()[1].strip("'\""))
            elif low.startswith("@data"):
                break
        else:
            raise SchemaMismatch("ulb: the ARFF file has no @data section")
        return pd.read_csv(fh, header=None, names=names, quotechar="'", nrows=nrows)


def load_ulb(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """ULB creditcard: ARFF (OpenML) or CSV (Kaggle). ``Time`` is seconds since the first transaction (48 hours in all)."""
    df = _read_arff(path, nrows) if path.suffix.lower() == ".arff" else pd.read_csv(path, nrows=nrows)
    _require(df, ["Time", "Amount", "Class"], "ulb")
    std = {
        "event_time": TIME_ANCHOR + pd.to_timedelta(pd.to_numeric(df["Time"]), unit="s"),
        "account_id": np.full(len(df), -1, dtype="int64"),
        "counterparty_id": np.full(len(df), -1, dtype="int64"),
        "counterparty_type": "none",
        "amount": pd.to_numeric(df["Amount"]).astype("float64"),
        "is_fraud": _flag(pd.to_numeric(df["Class"])),
    }
    return _assemble(std, df.drop(columns=["Amount", "Class"]))


# -------------------------------------------------------------------------------------------------------------- PaySim


def load_paysim(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """PaySim: ``step`` is hours since the start; ``nameOrig`` and ``nameDest`` share one id space (C... and M...)."""
    df = pd.read_csv(path, nrows=nrows)
    _require(df, ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"], "paysim")
    acct, cp = _codes(df["nameOrig"], df["nameDest"])
    merchant = df["nameDest"].astype(str).str.startswith("M")
    std = {
        "event_time": TIME_ANCHOR + pd.to_timedelta(pd.to_numeric(df["step"]), unit="h"),
        "account_id": acct,
        "counterparty_id": cp,
        "counterparty_type": np.where(merchant, "merchant", "account"),
        "amount": pd.to_numeric(df["amount"]).astype("float64"),
        "is_fraud": _flag(df["isFraud"]),
    }
    return _assemble(std, df.drop(columns=["amount", "isFraud"]))


# ------------------------------------------------------------------------------------------------------------- Sparkov


def _sniff_sep(path: Path) -> str:
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
    return "|" if first.count("|") > first.count(",") else ","


def load_sparkov(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Sparkov: a Kaggle CSV (comma, one time column) or a generator output folder (pipe, date and time columns)."""
    frames = []
    left = nrows
    for f in _csv_files(path):
        if left is not None and left <= 0:
            break
        part = pd.read_csv(f, sep=_sniff_sep(f), nrows=left)
        if "trans_date_trans_time" in part.columns or {"trans_date", "trans_time"} <= set(part.columns):
            frames.append(part)  # the generator also writes files with no transactions (customer profiles): skipped
            if left is not None:
                left -= len(part)
    if not frames:
        raise SchemaMismatch(f"sparkov: no transaction file with a time column found at {path}")
    df = pd.concat(frames, ignore_index=True)
    if "trans_date_trans_time" not in df.columns:
        df["trans_date_trans_time"] = df["trans_date"].astype(str) + " " + df["trans_time"].astype(str)
    df = df.drop(columns=[c for c in ("Unnamed: 0",) if c in df.columns])
    _require(df, ["cc_num", "merchant", "amt", "is_fraud"], "sparkov")
    std = {
        "event_time": pd.to_datetime(df["trans_date_trans_time"]),
        "account_id": _codes(df["cc_num"])[0],
        "counterparty_id": _codes(df["merchant"])[0],
        "counterparty_type": "merchant",
        "amount": pd.to_numeric(df["amt"]).astype("float64"),
        "is_fraud": _flag(df["is_fraud"]),
    }
    return _assemble(std, df.drop(columns=["amt", "is_fraud"]))


# ----------------------------------------------------------------------------------------------------------- TabFormer


def load_tabformer(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """TabFormer: date from Year, Month, Day and ``Time`` (HH:MM); ``Amount`` like "$12.50" (negative = refund)."""
    df = pd.read_csv(path, nrows=nrows)
    _require(df, ["User", "Year", "Month", "Day", "Time", "Amount", "Merchant Name", "Is Fraud?"], "tabformer")
    day = pd.to_datetime({"year": df["Year"], "month": df["Month"], "day": df["Day"]})
    clock = pd.to_timedelta(df["Time"].astype(str).str.strip() + ":00")
    amount = pd.to_numeric(df["Amount"].astype(str).str.replace(r"[$,\s]", "", regex=True))
    std = {
        "event_time": day + clock,
        "account_id": pd.to_numeric(df["User"]).astype("int64"),
        "counterparty_id": _codes(df["Merchant Name"])[0],
        "counterparty_type": "merchant",
        "amount": amount.astype("float64"),
        "is_fraud": _flag(df["Is Fraud?"]),
    }
    return _assemble(std, df.drop(columns=["Amount", "Is Fraud?"]))


# ------------------------------------------------------------------------------------------------------------ AMLworld


def load_amlworld(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """AMLworld: an account is (bank, account number); ``amount`` is ``Amount Paid`` in ``Payment Currency``, not converted."""
    df = pd.read_csv(path, nrows=nrows, dtype=str)
    _require(df, ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Paid", "Is Laundering"], "amlworld")
    src = df["From Bank"].astype(str) + ":" + df["Account"].astype(str)
    dst = df["To Bank"].astype(str) + ":" + df["Account.1"].astype(str)
    acct, cp = _codes(src, dst)
    for col in ("Amount Paid", "Amount Received"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col])
    std = {
        "event_time": pd.to_datetime(df["Timestamp"]),
        "account_id": acct,
        "counterparty_id": cp,
        "counterparty_type": "account",
        "amount": df["Amount Paid"].astype("float64"),
        "is_fraud": _flag(df["Is Laundering"]),
    }
    return _assemble(std, df.drop(columns=["Amount Paid", "Is Laundering"]))


# ------------------------------------------------------------------------------------------------------ gen-fraud-graph


def load_gen_fraud_graph(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """gen-fraud-graph output folder: ``transactions/`` plus ``fraud/transactions_fraud*`` (the ring edges, all labelled fraud).

    ``nrows`` limits the ordinary transaction files only; every ring edge is always included.
    """
    if not path.is_dir():
        raise SchemaMismatch(f"gen_fraud_graph: expected the generator's output folder, got a file: {path}")
    tx_dir, fraud_dir = path / "transactions", path / "fraud"
    if not tx_dir.is_dir() or not fraud_dir.is_dir():
        raise SchemaMismatch(f"gen_fraud_graph: {path} needs transactions/ and fraud/ sub-folders (the generator's layout)")
    ring_files = [f for f in _csv_files(fraud_dir) if f.name.startswith("transactions_fraud")]
    if not ring_files:
        raise SchemaMismatch(f"gen_fraud_graph: no transactions_fraud file in {fraud_dir}; without it no row has a label")
    keep = lambda c: c != "embedding"  # noqa: E731 (the embedding vectors are large and not an event field)
    normal = _read_many(_csv_files(tx_dir), nrows, usecols=keep)
    rings = _read_many(ring_files, None, usecols=keep)
    _require(normal, ["tx_id", "src_id", "dst_id", "amount", "timestamp"], "gen_fraud_graph")
    _require(rings, ["tx_id"], "gen_fraud_graph")
    df = pd.concat([rings, normal], ignore_index=True).drop_duplicates("tx_id", keep="first").reset_index(drop=True)
    is_ring = df["tx_id"].isin(set(rings["tx_id"]))
    acct, cp = _codes(df["src_id"], df["dst_id"])
    std = {
        "event_time": pd.to_datetime(df["timestamp"]),
        "account_id": acct,
        "counterparty_id": cp,
        "counterparty_type": "account",
        "amount": pd.to_numeric(df["amount"]).astype("float64"),
        "is_fraud": is_ring.to_numpy(dtype="int64"),
    }
    return _assemble(std, df.drop(columns=["amount"]))


LOADERS: dict[str, Callable[..., pd.DataFrame]] = {
    "ulb": load_ulb,
    "paysim": load_paysim,
    "sparkov": load_sparkov,
    "tabformer": load_tabformer,
    "amlworld": load_amlworld,
    "gen_fraud_graph": load_gen_fraud_graph,
}
