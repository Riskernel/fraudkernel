"""Errors raised by the dataset loaders. Each maps to one CLI exit code (see ``fraudkernel data --help``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fraudkernel.data.registry import DatasetInfo


class DataError(Exception):
    """Base class of every error the data package raises on purpose."""

    exit_code = 3


class UnknownDataset(DataError):
    """The dataset name is not in the registry (CLI exit code 2)."""

    exit_code = 2


class PathNotFound(DataError):
    """A ``path=`` argument points at nothing (CLI exit code 2)."""

    exit_code = 2


class ChecksumMismatch(DataError):
    """A file's SHA-256 differs from the pinned value (CLI exit code 3)."""

    exit_code = 3


class SchemaMismatch(DataError):
    """The file does not have the columns or layout the loader expects (CLI exit code 3)."""

    exit_code = 3


class ManualDownloadRequired(DataError):
    """The data cannot be fetched without a login or has no stable direct link (CLI exit code 5).

    ``str(error)`` holds the step-by-step instructions from the registry.
    """

    exit_code = 5

    def __init__(self, info: DatasetInfo, cache_dir: str) -> None:
        self.info = info
        self.cache_dir = cache_dir
        super().__init__(f"{info.name}: manual download required.\n{info.manual_download.format(cache_dir=cache_dir)}")
