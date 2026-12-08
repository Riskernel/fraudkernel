"""Safety of the MCP server's local tools and clients: which configs run, what an error may show, what a run may overwrite."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import anyio
import pytest
from mcp import Client

from fraudkernel.mcp import HttpServeClient, InMemoryServe, LocalOps, ServeError, build_server
from fraudkernel.mcp.local import OpsError
from fraudkernel.schema import ResultRecord

REPO = Path(__file__).resolve().parents[2]
SECRET = "hunter2-not-real"
GOOD_YAML = (REPO / "experiments" / "smoke.yaml").read_text(encoding="utf-8")


@pytest.fixture
def dirs(tmp_path: Path):
    exp = tmp_path / "experiments"
    exp.mkdir()
    (exp / "smoke.yaml").write_text(GOOD_YAML, encoding="utf-8")
    return exp, tmp_path / "results"


@pytest.fixture(scope="module")
def base_record(tmp_path_factory) -> ResultRecord:
    """One real tiny run, reused: the tests below stub run_config with copies of it."""
    d = tmp_path_factory.mktemp("base")
    ops = LocalOps(d / "r", REPO / "experiments")
    out = ops.run_benchmark("smoke", ["cnp_card_testing"], [0], 3000)
    return ResultRecord.model_validate_json(Path(out["out"]).read_text(encoding="utf-8"))


def _stub_run(monkeypatch, rec: ResultRecord, full_spec: bool) -> list[dict]:
    calls: list[dict] = []
    doc = json.loads(rec.to_json())
    doc["dataset"]["full_spec"] = full_spec
    stub = ResultRecord.model_validate(doc)

    def fake(cfg, **kw):
        calls.append(kw)
        return stub

    monkeypatch.setattr("fraudkernel.bench.runner.run_config", fake)
    return calls


# ---- B5: only configs inside the experiments folder, and errors never echo file contents ------------------------------


def test_a_yaml_outside_the_experiments_folder_is_refused(dirs, tmp_path):
    exp, res = dirs
    outside = tmp_path / "elsewhere.yaml"
    outside.write_text(f"db_password: {SECRET}\n", encoding="utf-8")
    ops = LocalOps(res, exp)
    for ref in (str(outside), "../elsewhere.yaml", str(outside.with_suffix("")), "/etc/hostname.yaml"):
        with pytest.raises(OpsError, match="no experiment config") as e:
            ops.resolve_config(ref)
        assert SECRET not in str(e.value)


def test_a_symlink_that_leaves_the_folder_is_refused(dirs, tmp_path):
    exp, res = dirs
    target = tmp_path / "secret.yaml"
    target.write_text(f"db_password: {SECRET}\n", encoding="utf-8")
    (exp / "link.yaml").symlink_to(target)
    ops = LocalOps(res, exp)
    for ref in ("link", "link.yaml", str(exp / "link.yaml")):
        with pytest.raises(OpsError, match="no experiment config"):
            ops.resolve_config(ref)


def test_names_and_paths_inside_the_folder_still_resolve(dirs):
    exp, res = dirs
    ops = LocalOps(res, exp)
    want = (exp / "smoke.yaml").resolve()
    assert ops.resolve_config("smoke") == want
    assert ops.resolve_config("smoke.yaml") == want
    assert ops.resolve_config(str(exp / "smoke.yaml")) == want


@pytest.mark.parametrize(
    "text",
    [
        f"name: x\nextra_setting: {SECRET}\n",  # unknown key
        f"name: smoke\nbenchmark: fk-bench-v2\nn_events: {SECRET}\n",  # wrong type
        f"db_password: {SECRET}\nname: [unclosed\n",  # not valid YAML, with a value on the line
        f"- {SECRET}\n- b\n",  # not a mapping
        f"name: {SECRET}/../x\nbenchmark: fk-bench-v2\n",  # an unsafe name
    ],
)
def test_errors_never_echo_the_file(dirs, text):
    exp, res = dirs
    (exp / "bad.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(OpsError) as e:
        LocalOps(res, exp).run_benchmark("bad")
    assert SECRET not in str(e.value)
    assert not res.exists() or not list(res.glob("*.json"))


def test_an_oversized_config_is_refused_unread(dirs):
    exp, res = dirs
    (exp / "big.yaml").write_text("# " + "x" * 200_000 + "\n", encoding="utf-8")
    with pytest.raises(OpsError, match="too large"):
        LocalOps(res, exp).run_benchmark("big")


# ---- B6: an overridden run never replaces a full-spec result; sizes are capped ---------------------------------------


def test_an_overridden_run_writes_to_its_own_file(dirs, monkeypatch, base_record):
    exp, res = dirs
    calls = _stub_run(monkeypatch, base_record, full_spec=False)
    ops = LocalOps(res, exp)
    res.mkdir()
    full = res / "smoke.json"
    full.write_text("FULL-SPEC-RESULT", encoding="utf-8")
    out = ops.run_benchmark("smoke", n_events=1000)
    assert calls == [{"scenarios": None, "seeds": None, "n_events": 1000, "workers": 1}]
    assert Path(out["out"]) != full and Path(out["out"]).parent == res and Path(out["out"]).is_file()
    assert full.read_text(encoding="utf-8") == "FULL-SPEC-RESULT"
    again = ops.run_benchmark("smoke", n_events=1000)
    assert again["out"] == out["out"]  # the same override lands on the same file


def test_the_name_depends_on_the_override_not_on_the_stub(dirs, monkeypatch, base_record):
    exp, res = dirs
    _stub_run(monkeypatch, base_record, full_spec=False)
    ops = LocalOps(res, exp)
    a = ops.run_benchmark("smoke", n_events=1000)["out"]
    b = ops.run_benchmark("smoke", n_events=2000)["out"]
    c = ops.run_benchmark("smoke", seeds=[1])["out"]
    assert len({a, b, c}) == 3


def test_a_non_full_spec_result_never_replaces_a_full_spec_file(dirs, monkeypatch, base_record):
    exp, res = dirs
    ops = LocalOps(res, exp)
    res.mkdir()
    doc = json.loads(base_record.to_json())
    doc["dataset"]["full_spec"] = True
    existing = res / f"{base_record.config_name}.json"
    existing.write_text(json.dumps(doc), encoding="utf-8")
    before = existing.read_bytes()
    _stub_run(monkeypatch, base_record, full_spec=False)
    with pytest.raises(OpsError, match="full-spec"):
        ops.run_benchmark("smoke")  # no override, but the run is not full spec and would replace one that is
    assert existing.read_bytes() == before


@pytest.mark.parametrize(
    "kw",
    [
        {"n_events": 10**9},
        {"n_events": 0},
        {"n_events": -5},
        {"seeds": list(range(50))},
        {"seeds": []},
        {"seeds": [-1]},
        {"scenarios": []},
        {"scenarios": ["a", "b", "c", "d", "e"]},
    ],
)
def test_override_sizes_are_capped_before_anything_runs(dirs, monkeypatch, base_record, kw):
    exp, res = dirs
    calls = _stub_run(monkeypatch, base_record, full_spec=False)
    with pytest.raises(OpsError):
        LocalOps(res, exp).run_benchmark("smoke", **kw)
    assert calls == []
    assert not res.exists() or not list(res.glob("*.json"))


def test_run_benchmark_is_marked_destructive_and_the_reads_are_not(dirs):
    exp, res = dirs
    server = build_server(InMemoryServe(), LocalOps(res, exp))

    async def go():
        async with Client(server) as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}

    ann = anyio.run(go)
    assert ann["run_benchmark"].destructive_hint is True
    assert ann["get_leaderboard"].destructive_hint is False and ann["get_leaderboard"].read_only_hint is True
    assert ann["label_alert"].destructive_hint is False


# ---- N10: the HTTP adapter never follows a redirect (it would resend the key to another host) -------------------------


def test_the_http_client_does_not_follow_redirects_or_resend_the_key():
    seen: list[str] = []

    class Other(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.headers.get("x-api-key") or "")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    other = HTTPServer(("127.0.0.1", 0), Other)
    target = f"http://127.0.0.1:{other.server_address[1]}/stolen"

    class First(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

        def log_message(self, *a):
            pass

    first = HTTPServer(("127.0.0.1", 0), First)
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (other, first)]
    for t in threads:
        t.start()
    try:
        client = HttpServeClient(f"http://127.0.0.1:{first.server_address[1]}", api_key="k" * 20, timeout=5)
        with pytest.raises(ServeError) as e:
            client.get_alert("1")
        assert e.value.status == 302
    finally:
        for s in (other, first):
            s.shutdown()
            s.server_close()
    assert seen == []


# ---- N17: the held-word list covers the mcp, policy and explain files too -------------------------------------------


def test_held_words_do_not_appear_in_the_mcp_policy_or_explain_files():
    held = [
        "algo" + "gen", "cass" + "ette", "propo" + "ser", "ho" + "lm", "wil" + "son", "seal" + "ing", "adjudi" + "cat",
        "break" + "-even", "decision " + "ledger", "admission " + "cert", "pat" + "ent",
    ]  # fmt: skip
    roots = [REPO / "src/fraudkernel/mcp", REPO / "src/fraudkernel/policy", REPO / "src/fraudkernel/explain"]
    roots += [REPO / "tests/mcp_server", REPO / "tests/policy"]
    me = Path(__file__).resolve()
    hits = []
    for root in roots:
        for f in root.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".yaml", ".md") and f.resolve() != me:
                low = f.read_text(encoding="utf-8").lower()
                hits += [(f.name, w) for w in held if w in low]
    assert hits == []
