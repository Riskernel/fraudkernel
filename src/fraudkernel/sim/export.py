"""Parquet and CSV export with a small JSON data card."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from fraudkernel.columns import ROLES


def to_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to a Parquet file (parent folders are created) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)  # pandas stores df.attrs (scenario, seed, ...) in the file
    return path


def to_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to a CSV file (parent folders are created) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def export(df: pd.DataFrame, directory: str | Path, formats: Sequence[str] = ("parquet", "csv")) -> list[Path]:
    """Write ``<scenario>_seed<seed>.<fmt>`` files plus a ``.json`` data card; return the paths."""
    unknown = set(formats) - {"parquet", "csv"}
    if unknown:
        raise ValueError(f"unknown format(s) {sorted(unknown)}; use 'parquet' and/or 'csv'")
    d = Path(directory)
    stem = f"{df.attrs.get('scenario', 'fraudkernel')}_seed{df.attrs.get('seed', 0)}"
    out = []
    if "parquet" in formats:
        out.append(to_parquet(df, d / f"{stem}.parquet"))
    if "csv" in formats:
        out.append(to_csv(df, d / f"{stem}.csv"))
    card = dict(df.attrs) | {"rows": len(df), "columns": {c: str(t) for c, t in df.dtypes.items()}}
    card["roles"] = {role: [c for c in cols if c in df.columns] for role, cols in ROLES.items()}
    card["roles_note"] = (
        "truth columns are known only because this is a simulation and leak the label; label_process columns are "
        "usable only through fraudkernel.sim.labels_as_of; train on feature columns only."
    )
    p = d / f"{stem}.json"
    p.write_text(json.dumps(card, indent=2, default=str))
    return [*out, p]
