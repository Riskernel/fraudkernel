"""Download, cache and checksum behaviour. The network is never touched: the downloader is replaced or faked."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
from pathlib import Path

import pytest

from fraudkernel import data
from fraudkernel.data import registry
from fraudkernel.data.errors import ChecksumMismatch, ManualDownloadRequired, PathNotFound, UnknownDataset

fetch_mod = importlib.import_module("fraudkernel.data.fetch")  # `data.fetch` is the function; this is the module

PAYLOAD = b"Time,Amount,Class\n0,1.0,0\n"
GOOD = hashlib.sha256(PAYLOAD).hexdigest()


def _pin(monkeypatch, name: str = "ulb", *, sha256: str | None = GOOD, url: str | None = "https://example.invalid/c.arff"):
    """Replace the first file of ``name`` in the registry (no repo or network state is touched)."""
    info = registry._REGISTRY[name]
    first = dataclasses.replace(info.files[0], sha256=sha256, url=url)
    monkeypatch.setitem(registry._REGISTRY, name, dataclasses.replace(info, files=(first, *info.files[1:])))
    return first


@pytest.fixture
def fake_download(monkeypatch):
    calls: list[str] = []

    def _dl(url: str, dest: Path, max_bytes: int) -> None:
        calls.append(url)
        dest.write_bytes(PAYLOAD)

    monkeypatch.setattr(fetch_mod, "_download", _dl)
    return calls


def test_sha256_path_matches_hashlib_and_folder_digest_depends_on_names_and_contents(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(PAYLOAD)
    assert data.sha256_path(f) == GOOD
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    for d, name in ((d1, "x.csv"), (d2, "y.csv")):
        (d / "sub").mkdir(parents=True)
        (d / "sub" / name).write_bytes(PAYLOAD)
    assert data.sha256_path(d1) == data.sha256_path(d1)
    assert data.sha256_path(d1) != data.sha256_path(d2)  # same bytes, different file name


def test_verify_checksum_verified_mismatch_and_unpinned(tmp_path, monkeypatch):
    first = _pin(monkeypatch)
    ok = tmp_path / first.name
    ok.write_bytes(PAYLOAD)
    res = data.verify_checksum("ulb", ok)
    assert (res.status, res.expected, res.actual, res.ok) == ("verified", GOOD, GOOD, True)

    ok.write_bytes(PAYLOAD + b"1,2.0,1\n")
    bad = data.verify_checksum("ulb", ok)  # never raises; reports
    assert bad.status == "mismatch" and bad.ok is False and bad.expected == GOOD and bad.actual != GOOD

    csv = tmp_path / "creditcard.csv"  # in the registry, with no pinned hash
    csv.write_bytes(PAYLOAD)
    res = data.verify_checksum("ulb", csv)
    assert res.status == "unpinned" and res.actual == GOOD and "no hash" in res.note

    other = tmp_path / "my_copy.csv"  # not in the registry at all
    other.write_bytes(PAYLOAD)
    res = data.verify_checksum("ulb", other)
    assert res.status == "unpinned" and "not in the registry" in res.note
    assert res.to_dict()["status"] == "unpinned"


def test_verify_checksum_missing_path_and_unknown_dataset(tmp_path):
    with pytest.raises(PathNotFound):
        data.verify_checksum("ulb", tmp_path / "missing")
    with pytest.raises(UnknownDataset):
        data.verify_checksum("nope", tmp_path)


def test_fetch_path_returns_the_users_file_and_raises_on_a_pinned_mismatch(tmp_path, monkeypatch):
    first = _pin(monkeypatch)
    mine = tmp_path / first.name
    mine.write_bytes(PAYLOAD)
    assert data.fetch("ulb", path=mine) == mine
    mine.write_bytes(b"tampered")
    with pytest.raises(ChecksumMismatch, match="pinned value"):
        data.fetch("ulb", path=mine)
    with pytest.raises(PathNotFound):
        data.fetch("ulb", path=tmp_path / "missing.arff")


def test_fetch_downloads_once_verifies_and_then_serves_from_the_cache(tmp_path, monkeypatch, fake_download):
    first = _pin(monkeypatch)
    cache = tmp_path / "cache"
    got = data.fetch("ulb", cache_dir=cache)
    assert got == cache / "ulb" / first.name and got.read_bytes() == PAYLOAD
    assert fake_download == ["https://example.invalid/c.arff"]
    assert not list((cache / "ulb").glob("*.part"))
    assert data.fetch("ulb", cache_dir=cache) == got
    assert len(fake_download) == 1  # the second call never downloads


def test_fetch_unpinned_download_is_kept_and_reports_unpinned(tmp_path, monkeypatch, fake_download):
    _pin(monkeypatch, sha256=None)
    path, res = fetch_mod.resolve("ulb", cache_dir=tmp_path)
    assert path.exists() and res.status == "unpinned"


def test_fetch_bad_download_is_deleted_and_raises(tmp_path, monkeypatch, fake_download):
    _pin(monkeypatch, sha256="0" * 64)
    with pytest.raises(ChecksumMismatch, match="the download has sha256"):
        data.fetch("ulb", cache_dir=tmp_path)
    assert not list(tmp_path.rglob("creditcard_1597.arff*"))  # neither the file nor a .part is left behind


def test_fetch_interrupted_download_leaves_no_partial_file(tmp_path, monkeypatch):
    _pin(monkeypatch)

    def _boom(url: str, dest: Path, max_bytes: int) -> None:
        dest.write_bytes(b"half")
        raise ConnectionError("dropped")

    monkeypatch.setattr(fetch_mod, "_download", _boom)
    with pytest.raises(ConnectionError):
        data.fetch("ulb", cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.part")) and not list(tmp_path.rglob("creditcard_1597.arff"))


@pytest.mark.parametrize("name", ["paysim", "sparkov", "amlworld", "tabformer", "gen_fraud_graph"])
def test_datasets_without_a_direct_link_raise_manual_download_required(tmp_path, name, fake_download):
    with pytest.raises(ManualDownloadRequired) as err:
        data.fetch(name, cache_dir=tmp_path)
    assert err.value.exit_code == 5 and err.value.info.name == name
    assert str(tmp_path) in str(err.value) and name in str(err.value)
    assert fake_download == []  # no download was attempted


def test_a_file_placed_in_the_cache_is_found_without_download(tmp_path, fake_download):
    target = tmp_path / "paysim" / "PS_20174392719_1491204439457_log.csv"
    target.parent.mkdir()
    target.write_text("step\n")
    assert data.fetch("paysim", cache_dir=tmp_path) == target


def test_a_folder_dataset_in_the_cache_is_found_but_an_empty_folder_is_not(tmp_path):
    folder = tmp_path / "gen_fraud_graph"
    folder.mkdir()
    with pytest.raises(ManualDownloadRequired):
        data.fetch("gen_fraud_graph", cache_dir=tmp_path)
    (folder / "transactions").mkdir()
    assert data.fetch("gen_fraud_graph", cache_dir=tmp_path) == folder


class _Resp:
    """A stand-in for the object urlopen returns."""

    def __init__(self, body: bytes, length: str | None):
        self._body, self.headers = body, ({"Content-Length": length} if length is not None else {})

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n: int) -> bytes:
        chunk, self._body = self._body[:n], self._body[n:]
        return chunk


def _fake_urlopen(monkeypatch, body: bytes, length: str | None = None):
    seen = {}

    def _open(req, timeout):
        seen["agent"] = req.get_header("User-agent")
        return _Resp(body, length)

    monkeypatch.setattr(fetch_mod.urllib.request, "urlopen", _open)
    return seen


def test_download_streams_the_body_to_disk(tmp_path, monkeypatch):
    seen = _fake_urlopen(monkeypatch, PAYLOAD, str(len(PAYLOAD)))
    dest = tmp_path / "out"
    fetch_mod._download("https://example.invalid/x", dest, 1024)
    assert dest.read_bytes() == PAYLOAD and seen["agent"] == "fraudkernel-data"


def test_download_refuses_plain_http(tmp_path):
    with pytest.raises(ValueError, match="non-https"):
        fetch_mod._download("http://example.invalid/x", tmp_path / "out", 1024)


def test_download_stops_when_the_server_announces_too_much(tmp_path, monkeypatch):
    _fake_urlopen(monkeypatch, PAYLOAD, "999999")
    with pytest.raises(ValueError, match="announces"):
        fetch_mod._download("https://example.invalid/x", tmp_path / "out", 1024)


def test_download_stops_at_the_byte_cap_when_no_length_is_announced(tmp_path, monkeypatch):
    _fake_urlopen(monkeypatch, b"x" * 5000, None)
    with pytest.raises(ValueError, match="passed the 1024 byte cap"):
        fetch_mod._download("https://example.invalid/x", tmp_path / "out", 1024)
