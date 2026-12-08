"""Loaders for open-licensed public fraud datasets, fetched from their source or supplied by you, never redistributed.

    from fraudkernel import data
    data.list_datasets()                       # what is registered, with licences
    data.fetch("ulb")                          # download (no login needed) and checksum; returns a local path
    df = data.load("paysim", path="my.csv")    # event-layout frame; the source label is the truth column is_fraud

Datasets that need a login raise :class:`ManualDownloadRequired` with the steps; point ``path=`` at the file you downloaded.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraudkernel.data.errors import (
    ChecksumMismatch,
    DataError,
    ManualDownloadRequired,
    PathNotFound,
    SchemaMismatch,
    UnknownDataset,
)
from fraudkernel.data.fetch import DEFAULT_CACHE_DIR, ChecksumResult, fetch, resolve, sha256_path, verify_checksum
from fraudkernel.data.loaders import LOADERS, STANDARD_COLUMNS
from fraudkernel.data.registry import DatasetInfo, FileInfo, get_info, list_datasets

__all__ = [
    "DEFAULT_CACHE_DIR",
    "STANDARD_COLUMNS",
    "ChecksumMismatch",
    "ChecksumResult",
    "DataError",
    "DatasetInfo",
    "FileInfo",
    "ManualDownloadRequired",
    "PathNotFound",
    "SchemaMismatch",
    "UnknownDataset",
    "fetch",
    "get_info",
    "list_datasets",
    "load",
    "sha256_path",
    "verify_checksum",
]


def load(
    name: str,
    *,
    path: str | Path | None = None,
    nrows: int | None = None,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load a dataset as an event-layout frame (see :mod:`fraudkernel.data.loaders`).

    ``path`` is a file or folder you downloaded; without it the cached copy is used (and fetched when no login is needed).
    ``nrows`` reads only the first rows of the file. ``df.attrs`` records the dataset, licence, whether it is generated, the
    source SHA-256 and the checksum status (``verified`` or ``unpinned``).
    """
    info = get_info(name)
    src, check = resolve(name, cache_dir=cache_dir, path=path)
    df = LOADERS[name](src, nrows)
    df.attrs.update(
        dataset=name,
        licence=info.licence,
        generated=info.generated,
        source_sha256=check.actual,
        checksum_status=check.status,
        source_path=str(src),
    )
    return df
