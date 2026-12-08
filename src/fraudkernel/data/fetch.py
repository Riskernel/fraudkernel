"""Download, cache and checksum dataset files. Dataset bytes go only to the user's cache directory, never into the repo."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fraudkernel.data.errors import ChecksumMismatch, ManualDownloadRequired, PathNotFound
from fraudkernel.data.registry import DatasetInfo, get_info

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fraudkernel" / "data"
DEFAULT_MAX_BYTES = 2 * 1024**3  # refuse to stream more than 2 GiB into the cache
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ChecksumResult:
    """Outcome of comparing a local file with the registry: ``verified``, ``mismatch`` or ``unpinned``.

    ``unpinned`` means the registry holds no hash for this file, so nothing was checked; ``actual`` is still the
    SHA-256 computed from the bytes (for a folder, a digest over its sorted CSV files).
    """

    status: str
    path: str
    expected: str | None
    actual: str | None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.status != "mismatch"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_path(path: str | Path) -> str:
    """SHA-256 of a file, streamed. For a folder: the digest of the sorted lines ``<relative path>\\t<file sha256>``."""
    p = Path(path)
    if p.is_dir():
        lines = [f"{f.relative_to(p).as_posix()}\t{sha256_path(f)}\n" for f in sorted(p.rglob("*")) if f.is_file()]
        return hashlib.sha256("".join(lines).encode()).hexdigest()
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(name: str, path: str | Path) -> ChecksumResult:
    """Compare ``path`` with the hash pinned for the registry file of the same name.

    A file whose name is not in the registry, or whose registry entry has no hash, is reported as ``unpinned``.
    Never raises on a mismatch; :func:`fetch` and :func:`fraudkernel.data.load` do.
    """
    info = get_info(name)
    p = Path(path)
    if not p.exists():
        raise PathNotFound(f"no such file or folder: {p}")
    actual = sha256_path(p)
    entry = next((f for f in info.files if f.name == p.name), None)
    if entry is None:
        return ChecksumResult("unpinned", str(p), None, actual, "file name is not in the registry; nothing to compare")
    if entry.sha256 is None:
        return ChecksumResult("unpinned", str(p), None, actual, "the registry pins no hash for this file")
    if actual == entry.sha256:
        return ChecksumResult("verified", str(p), entry.sha256, actual)
    return ChecksumResult("mismatch", str(p), entry.sha256, actual, "the file differs from the pinned hash")


def _download(url: str, dest: Path, max_bytes: int) -> None:
    """Stream ``url`` (https only) to ``dest``, stopping with an error if it passes ``max_bytes``."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-https download link: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "fraudkernel-data"})  # noqa: S310 (https checked above)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:  # noqa: S310
        declared = resp.headers.get("Content-Length")
        if declared is not None and int(declared) > max_bytes:
            raise ValueError(f"the server announces {declared} bytes, over the {max_bytes} byte cap")
        total = 0
        while chunk := resp.read(_CHUNK):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"download passed the {max_bytes} byte cap and was stopped")
            out.write(chunk)


def resolve(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    path: str | Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[Path, ChecksumResult]:
    """Find or fetch the data for ``name``; returns the local path and its checksum result (the work behind :func:`fetch`)."""
    info = get_info(name)
    cache = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_CACHE_DIR
    if path is not None:
        p = Path(path).expanduser()
        if not p.exists():
            raise PathNotFound(f"no such file or folder: {p}")
        return p, _checked(name, p)
    target = _cache_target(info, cache)
    if target.exists() and (target.is_file() or any(target.iterdir())):
        return target, _checked(name, target)
    entry = info.files[0] if info.files else None
    if info.needs_login or entry is None or entry.url is None:
        raise ManualDownloadRequired(info, str(cache))
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        _download(entry.url, part, max_bytes)
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    result = verify_checksum(name, target)
    if not result.ok:
        target.unlink()  # a file this call just created; a bad download is never kept
        raise ChecksumMismatch(f"{name}: the download has sha256 {result.actual}, the pinned value is {result.expected}")
    return target, result


def _cache_target(info: DatasetInfo, cache: Path) -> Path:
    """Where a dataset lives inside the cache: the folder for directory datasets, else its default file."""
    if info.layout == "directory" or not info.files:
        return cache / info.name
    return cache / info.name / info.files[0].name


def _checked(name: str, p: Path) -> ChecksumResult:
    result = verify_checksum(name, p)
    if not result.ok:
        raise ChecksumMismatch(f"{name}: {p} has sha256 {result.actual}, the pinned value is {result.expected}")
    return result


def fetch(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    path: str | Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Path:
    """Return a local path to the dataset, downloading it into ``cache_dir`` when that needs no login.

    ``path=`` points at a file (or folder) you downloaded yourself; it is checked against the pinned hash when one exists.
    Raises :class:`ManualDownloadRequired` when the data needs a login or has no direct link, :class:`ChecksumMismatch`
    when a pinned hash does not match, :class:`PathNotFound` when ``path`` is missing.
    """
    return resolve(name, cache_dir=cache_dir, path=path, max_bytes=max_bytes)[0]
