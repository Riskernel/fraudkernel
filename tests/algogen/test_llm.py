from __future__ import annotations

import json
import sys
import types

import pytest

from fraudkernel.algogen import (
    BudgetExceeded,
    Cassette,
    CassetteMiss,
    LLMClient,
    LLMError,
    MissingCredentials,
    extract_json,
)
from fraudkernel.algogen.llm import request_key


class FakeTransport:
    def __init__(self, text="hello", n_in=100, n_out=50):
        self.calls = []
        self.text, self.n_in, self.n_out = text, n_in, n_out

    def __call__(self, system, prompt, temperature, max_tokens):
        self.calls.append(prompt)
        return self.text, self.n_in, self.n_out


def test_live_then_cache_hit_does_not_call_twice():
    t = FakeTransport()
    c = LLMClient(mode="live", transport=t)
    a, b = c.complete("q"), c.complete("q")
    assert (a.source, b.source) == ("live", "cache")
    assert len(t.calls) == 1 and a.text == b.text == "hello"
    assert b.usd == 0.0 and a.usd > 0 and c.spent_usd == pytest.approx(a.usd)


def test_disk_cache_survives_a_new_client(tmp_path):
    LLMClient(mode="live", transport=FakeTransport(), cache_dir=tmp_path).complete("q")
    t2 = FakeTransport("other")
    r = LLMClient(mode="live", transport=t2, cache_dir=tmp_path).complete("q")
    assert r.source == "cache" and r.text == "hello" and not t2.calls


def test_record_then_replay_roundtrip(tmp_path):
    path = tmp_path / "c.json"
    rec = LLMClient(mode="record", cassette=path, transport=FakeTransport("answer"), base_url="http://127.0.0.1:8318")
    assert rec.complete("what?", system="s").source == "live"
    raw = json.loads(path.read_text())
    assert raw["meta"]["base_url"] == "http://127.0.0.1:8318" and len(raw["entries"]) == 1
    rep = LLMClient.replay(path)
    r = rep.complete("what?", system="s")
    assert (r.source, r.text, r.usd) == ("cassette", "answer", 0.0)


def test_replay_miss_is_a_clear_error(tmp_path):
    path = tmp_path / "c.json"
    LLMClient(mode="record", cassette=path, transport=FakeTransport()).complete("known")
    with pytest.raises(CassetteMiss, match="re-record"):
        LLMClient.replay(path).complete("unknown prompt")


def test_replay_on_missing_file_is_a_miss_not_a_crash(tmp_path):
    with pytest.raises(CassetteMiss):
        LLMClient.replay(tmp_path / "nope.json").complete("q")


def test_budget_cap_blocks_before_the_call():
    t = FakeTransport()
    c = LLMClient(mode="live", transport=t, max_usd=0.0001)
    with pytest.raises(BudgetExceeded):
        c.complete("q" * 100, max_tokens=2000)
    assert not t.calls and c.spent_usd == 0.0


def test_budget_accumulates_across_calls():
    t = FakeTransport(n_in=1, n_out=100)  # 0.0015 notional per call at the default prices
    c = LLMClient(mode="live", transport=t, max_usd=0.004)
    c.complete("a", max_tokens=100)
    c.complete("b", max_tokens=100)
    with pytest.raises(BudgetExceeded):
        c.complete("c", max_tokens=100)
    assert len(t.calls) == 2 and c.spent_usd <= c.max_usd


def test_default_cap_is_one_dollar():
    assert LLMClient(mode="live", transport=FakeTransport()).max_usd == 1.0


def test_bad_arguments():
    with pytest.raises(ValueError):
        LLMClient(mode="nope")
    with pytest.raises(ValueError):
        LLMClient(provider="other")
    with pytest.raises(ValueError):
        LLMClient(max_usd=-1)
    with pytest.raises(ValueError):
        LLMClient(mode="replay")


def test_two_writers_to_one_cassette_both_survive(tmp_path):
    path = tmp_path / "c.json"
    a = LLMClient(mode="record", cassette=path, transport=FakeTransport("A"))
    b = LLMClient(mode="record", cassette=path, transport=FakeTransport("B"))
    a.complete("from a")
    b.complete("from b")  # b loaded the file before a wrote; its save must not drop a's entry
    assert len(Cassette(path)) == 2


def test_request_key_depends_on_every_input():
    base = request_key("m", "s", "p", 0.0, 10)
    assert len({base, request_key("m2", "s", "p", 0.0, 10), request_key("m", "s2", "p", 0.0, 10),
                request_key("m", "s", "p2", 0.0, 10), request_key("m", "s", "p", 0.5, 10),
                request_key("m", "s", "p", 0.0, 11)}) == 6  # fmt: skip


def test_auto_mode_prefers_cassette_then_goes_live(tmp_path):
    path = tmp_path / "c.json"
    LLMClient(mode="record", cassette=path, transport=FakeTransport("rec")).complete("q")
    t = FakeTransport("live")
    c = LLMClient(mode="auto", cassette=path, transport=t)
    assert c.complete("q").text == "rec" and not t.calls
    assert c.complete("new").source == "live"


def test_live_without_credentials_says_so(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(MissingCredentials):
        LLMClient(mode="live").complete("q")
    with pytest.raises(MissingCredentials):
        LLMClient(mode="live", provider="openai").complete("q")


def test_anthropic_transport_sends_no_temperature_and_reads_text(monkeypatch):
    seen = {}

    class Messages:
        def create(self, **kw):
            seen.update(kw)
            blocks = [types.SimpleNamespace(type="thinking", text="x"), types.SimpleNamespace(type="text", text="ok")]
            return types.SimpleNamespace(content=blocks, usage=types.SimpleNamespace(input_tokens=7, output_tokens=3))

    class Anthropic:
        def __init__(self, **kw):
            seen["init"] = kw
            self.messages = Messages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Anthropic))
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "t" * 12)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = LLMClient(mode="live", base_url="http://127.0.0.1:8318")
    r = c.complete("q", system="sys")
    assert r.text == "ok" and (r.input_tokens, r.output_tokens) == (7, 3)
    assert "temperature" not in seen and seen["system"] == "sys" and seen["model"] == "claude-sonnet-5-5"
    assert seen["init"]["base_url"] == "http://127.0.0.1:8318" and seen["init"]["api_key"] is None


def test_openai_compatible_transport(monkeypatch):
    seen = {}

    class Completions:
        def create(self, **kw):
            seen.update(kw)
            msg = types.SimpleNamespace(content="fine")
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(message=msg),
                ],
                usage=types.SimpleNamespace(prompt_tokens=5, completion_tokens=2),
            )

    class OpenAI:
        def __init__(self, **kw):
            seen["init"] = kw
            self.chat = types.SimpleNamespace(completions=Completions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    c = LLMClient("local-model", provider="openai", base_url="http://localhost:9/v1", api_key="k" * 8, mode="live")
    r = c.complete("q", system="s")
    assert r.text == "fine" and seen["messages"][0]["role"] == "system" and seen["init"]["base_url"] == "http://localhost:9/v1"


def test_missing_sdk_is_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import raises ImportError
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k" * 8)
    with pytest.raises(LLMError, match="llm extra"):
        LLMClient(mode="live").complete("q")


@pytest.mark.parametrize(
    "text,expected",
    [
        ('[{"a": 1}]', [{"a": 1}]),
        ('Here you go:\n```json\n{"x": [1, 2]}\n```', {"x": [1, 2]}),
        ('noise [not json {"k": 2} trailing', {"k": 2}),
    ],
)
def test_extract_json(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2"])
def test_extract_json_failure(text):
    with pytest.raises(ValueError):
        extract_json(text)
