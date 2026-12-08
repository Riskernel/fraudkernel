"""The `fraudkernel mcp serve` command: usage errors and the missing-extra path."""

from __future__ import annotations

import argparse
import builtins
import sys

from fraudkernel.cli import main
from fraudkernel.mcp.cli import run_serve


def _ns(**kw):
    base = dict(serve_url=None, demo=False, transport="stdio", host="127.0.0.1", port=8765, results_dir="r", experiments_dir="e")
    return argparse.Namespace(**{**base, **kw})


def test_no_backend_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.delenv("FRAUDKERNEL_SERVE_URL", raising=False)
    assert run_serve(_ns()) == 2
    assert "--serve-url" in capsys.readouterr().err


def test_demo_and_url_together_is_a_usage_error(capsys):
    assert run_serve(_ns(demo=True, serve_url="http://x")) == 2


def test_bad_url_is_a_usage_error(capsys):
    assert run_serve(_ns(serve_url="ftp://x")) == 2


def test_cli_registers_the_mcp_command(monkeypatch):
    monkeypatch.delenv("FRAUDKERNEL_SERVE_URL", raising=False)
    assert main(["mcp", "serve"]) == 2


def test_missing_extra_exits_3_with_the_install_hint(monkeypatch, capsys):
    real = builtins.__import__
    for k in [k for k in sys.modules if k == "mcp" or k.startswith(("mcp.", "mcp_types", "fraudkernel.mcp.server"))]:
        monkeypatch.delitem(sys.modules, k)

    def blocked(name, *a, **kw):
        if name == "mcp" or name.startswith(("mcp.", "mcp_types")):
            raise ImportError(f"blocked {name}")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", blocked)
    assert run_serve(_ns(demo=True)) == 3
    assert "fraudkernel[mcp]" in capsys.readouterr().err


# ---- B7: the HTTP transport is loopback by default and needs a token to leave it ---------------------------------------

import pytest  # noqa: E402

from fraudkernel.mcp import cli as mcp_cli  # noqa: E402

TOKEN = "t" * 24


class _Stub:
    def __init__(self):
        self.runs: list[tuple] = []

    def run(self, *a, **kw):
        self.runs.append((a, kw))


@pytest.fixture
def stub(monkeypatch):
    s = _Stub()
    monkeypatch.setattr("fraudkernel.mcp.server.build_server", lambda *a, **k: s)
    monkeypatch.setattr(mcp_cli, "serve_http", lambda server, host, port, token: s.runs.append((("http", host, port, token), {})))
    monkeypatch.delenv(mcp_cli.ENV_TOKEN, raising=False)
    return s


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "127.0.0.5", "", "example.com", "[::1]"])  # noqa: S104
def test_a_non_loopback_host_without_a_token_is_refused(stub, capsys, host):
    assert run_serve(_ns(demo=True, transport="streamable-http", host=host)) == 2
    err = capsys.readouterr().err
    assert mcp_cli.ENV_TOKEN in err
    assert stub.runs == []


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_need_no_token(stub, host):
    assert run_serve(_ns(demo=True, transport="streamable-http", host=host)) == 0
    assert stub.runs == [(("http", host, 8765, None), {})]


def test_a_non_loopback_host_with_a_token_runs_and_the_token_is_not_printed(stub, monkeypatch, capsys):
    monkeypatch.setenv(mcp_cli.ENV_TOKEN, TOKEN)
    assert run_serve(_ns(demo=True, transport="streamable-http", host="0.0.0.0")) == 0  # noqa: S104
    assert stub.runs == [(("http", "0.0.0.0", 8765, TOKEN), {})]  # noqa: S104
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err


def test_a_short_token_is_refused(stub, monkeypatch, capsys):
    monkeypatch.setenv(mcp_cli.ENV_TOKEN, "short")
    assert run_serve(_ns(demo=True, transport="streamable-http", host="0.0.0.0")) == 2  # noqa: S104
    assert "short" not in capsys.readouterr().err.replace("too short", "")
    assert stub.runs == []


def test_stdio_ignores_host_and_token(stub):
    assert run_serve(_ns(demo=True, transport="stdio", host="0.0.0.0")) == 0  # noqa: S104
    assert stub.runs == [(("stdio",), {})]


def test_the_default_host_is_loopback():
    p = argparse.ArgumentParser()
    mcp_cli.add_serve_arguments(p)
    assert p.parse_args(["--demo"]).host == "127.0.0.1"


def test_the_token_reaches_the_http_app_and_host_and_port_reach_uvicorn(monkeypatch):
    # serve_http itself runs; only the guard builder and uvicorn.run are replaced by recorders.
    s = _Stub()
    monkeypatch.setattr("fraudkernel.mcp.server.build_server", lambda *a, **k: s)
    monkeypatch.setenv(mcp_cli.ENV_TOKEN, "tok" * 8)
    built: list[tuple] = []
    ran: list[tuple] = []
    sentinel = object()

    def fake_build(server, host, token):
        built.append((server, host, token))
        return sentinel

    monkeypatch.setattr("fraudkernel.mcp.httpauth.build_http_app", fake_build)
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: ran.append((app, kw)))
    assert run_serve(_ns(demo=True, transport="streamable-http", host="0.0.0.0", port=9123)) == 0  # noqa: S104
    assert built == [(s, "0.0.0.0", "tok" * 8)]  # noqa: S104
    assert len(ran) == 1
    app, kw = ran[0]
    assert app is sentinel
    assert kw["host"] == "0.0.0.0"  # noqa: S104
    assert kw["port"] == 9123
