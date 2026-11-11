"""A small provider-agnostic LLM client with a hard dollar cap, a response cache and cassettes.

Two transports are supported: the Anthropic SDK (default model ``claude-sonnet-5-5``) and any
OpenAI-compatible base URL. Both SDKs live in the optional ``llm`` extra and are imported only
when a live call is made, so replaying a cassette needs no extra and no API key.

Modes
-----
``replay``  cassette only; a miss raises :class:`CassetteMiss` (what the notebooks use).
``record``  always call the model and append the answer to the cassette.
``live``    cache first, then the model; nothing is written to a cassette.
``auto``    cassette, then cache, then the model if credentials exist.

Prices are *illustrative list prices* used only to enforce the cap and to report a notional
cost; calls made through a flat-rate gateway cost nothing extra.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_USD = 1.0
# Illustrative USD per million tokens (input, output); only used for the cap and notional cost.
DEFAULT_PRICE_PER_MTOK = (3.0, 15.0)
MODES = ("auto", "replay", "record", "live")


class LLMError(RuntimeError):
    """Base class for client errors."""


class BudgetExceeded(LLMError):
    """The next call could push total spend over the hard cap."""


class CassetteMiss(LLMError):
    """Replay mode asked for a prompt that was never recorded."""


class MissingCredentials(LLMError):
    """A live call was needed but no API key (or token) is configured."""


@dataclass
class LLMResponse:
    """One model answer plus where it came from (``cassette``, ``cache`` or ``live``)."""

    text: str
    source: str
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    model: str = DEFAULT_MODEL
    latency_s: float = 0.0  # wall-clock seconds of the recorded call (0.0 for cassettes recorded before it was kept)


@dataclass
class CassetteMeta:
    """Provenance stored beside the recorded answers."""

    transport: str = ""
    base_url: str = ""
    model: str = DEFAULT_MODEL
    recorded_at: str = ""
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def request_key(model: str, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
    """Stable content hash of everything that shapes the answer."""
    blob = json.dumps([model, system, prompt, round(temperature, 6), max_tokens], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cassette:
    """A JSON file of recorded answers keyed by :func:`request_key`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = CassetteMeta()
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.meta = CassetteMeta(**raw.get("meta", {}))
            self.entries = raw.get("entries", {})

    def get(self, key: str) -> dict[str, Any] | None:
        """The recorded entry for ``key``, or ``None``."""
        return self.entries.get(key)

    def put(self, key: str, entry: dict[str, Any]) -> None:
        """Add one answer, merging with whatever another writer saved since we loaded (last write per key wins)."""
        if self.path.exists():
            on_disk = json.loads(self.path.read_text(encoding="utf-8")).get("entries", {})
            self.entries = {**on_disk, **self.entries}
        self.entries[key] = entry
        self.save()

    def save(self) -> None:
        """Write the cassette atomically (temp file, then rename)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": asdict(self.meta), "entries": self.entries}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self.entries)


Transport = Callable[[str, str, float, int], tuple[str, int, int]]
"""``(system, prompt, temperature, max_tokens) -> (text, input_tokens, output_tokens)``."""


class LLMClient:
    """Ask a model one question at a time, under a hard dollar cap.

    Args:
        model: model id; default ``claude-sonnet-5-5``.
        provider: ``"anthropic"`` or ``"openai"`` (any OpenAI-compatible server via ``base_url``).
        base_url: override the API endpoint (a gateway, a local server).
        api_key: key; falls back to ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` or ``OPENAI_API_KEY``.
        max_usd: hard cap on notional spend over the life of this client. Default 1 dollar.
        cache_dir: directory for the response cache; ``None`` keeps the cache in memory only.
        cassette: path of a cassette file for record / replay.
        mode: one of ``auto``, ``replay``, ``record``, ``live``.
        price_per_mtok: ``(input, output)`` USD per million tokens used for the cap.
        transport: inject a callable instead of a real SDK (used by tests).
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        provider: str = "anthropic",
        base_url: str | None = None,
        api_key: str | None = None,
        max_usd: float = DEFAULT_MAX_USD,
        cache_dir: str | Path | None = None,
        cassette: str | Path | None = None,
        mode: str = "auto",
        price_per_mtok: tuple[float, float] = DEFAULT_PRICE_PER_MTOK,
        transport: Transport | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if provider not in ("anthropic", "openai"):
            raise ValueError("provider must be 'anthropic' or 'openai'")
        if max_usd < 0:
            raise ValueError("max_usd must be >= 0")
        if mode in ("replay", "record") and cassette is None:
            raise ValueError(f"mode {mode!r} needs a cassette path")
        self.model, self.provider, self.base_url = model, provider, base_url
        self.max_usd, self.mode = float(max_usd), mode
        self.price = price_per_mtok
        self.spent_usd = 0.0
        self.calls = 0
        self._api_key = api_key
        self._transport = transport
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._mem_cache: dict[str, dict[str, Any]] = {}
        self.cassette = Cassette(cassette) if cassette else None

    # ------------------------------------------------------------------ public API
    @classmethod
    def replay(cls, cassette: str | Path, **kw: Any) -> LLMClient:
        """A client that only replays ``cassette``; needs no key and no network."""
        return cls(cassette=cassette, mode="replay", **kw)

    def complete(self, prompt: str, *, system: str = "", temperature: float = 0.0, max_tokens: int = 2000) -> LLMResponse:
        """Answer ``prompt``; see the class docstring for the lookup order."""
        key = request_key(self.model, system, prompt, temperature, max_tokens)
        if self.mode in ("auto", "replay") and self.cassette is not None:
            hit = self.cassette.get(key)
            if hit is not None:
                return self._from_entry(hit, "cassette")
            if self.mode == "replay":
                raise CassetteMiss(
                    f"no recorded answer for this prompt in {self.cassette.path.name} "
                    f"(key {key[:10]}); re-record with mode='record' and credentials"
                )
        if self.mode in ("auto", "live"):
            hit = self._cache_get(key)
            if hit is not None:
                return self._from_entry(hit, "cache")
        entry = self._call(system, prompt, temperature, max_tokens)
        self._cache_put(key, entry)
        if self.mode == "record" and self.cassette is not None:
            self.cassette.meta = CassetteMeta(
                transport=self.provider if self._transport is None else "injected",
                base_url=self.base_url or (os.environ.get("ANTHROPIC_BASE_URL", "") if self.provider == "anthropic" else ""),
                model=self.model,
                recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                note=self.cassette.meta.note,
                extra=self.cassette.meta.extra,
            )
            self.cassette.put(key, {**entry, "system": system, "prompt": prompt, "temperature": temperature})
        return self._from_entry(entry, "live", charge=True)

    def worst_case_usd(self, prompt: str, system: str, max_tokens: int) -> float:
        """Upper bound for one call: prompt size over 3 chars per token plus the full output allowance."""
        n_in = (len(prompt) + len(system)) // 3 + 1
        return (n_in * self.price[0] + max_tokens * self.price[1]) / 1e6

    # ------------------------------------------------------------------ internals
    def _from_entry(self, e: dict[str, Any], source: str, charge: bool = False) -> LLMResponse:
        usd = self._usd(e.get("input_tokens", 0), e.get("output_tokens", 0))
        if charge:
            self.spent_usd += usd
        return LLMResponse(
            e["text"],
            source,
            e.get("input_tokens", 0),
            e.get("output_tokens", 0),
            usd if charge else 0.0,
            self.model,
            float(e.get("latency_s", 0.0)),
        )

    def _usd(self, n_in: int, n_out: int) -> float:
        return (n_in * self.price[0] + n_out * self.price[1]) / 1e6

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if key in self._mem_cache:
            return self._mem_cache[key]
        if self._cache_dir is not None:
            f = self._cache_dir / f"{key}.json"
            if f.exists():
                entry = json.loads(f.read_text(encoding="utf-8"))
                self._mem_cache[key] = entry
                return entry
        return None

    def _cache_put(self, key: str, entry: dict[str, Any]) -> None:
        self._mem_cache[key] = entry
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            (self._cache_dir / f"{key}.json").write_text(json.dumps(entry), encoding="utf-8")

    def _call(self, system: str, prompt: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        worst = self.worst_case_usd(prompt, system, max_tokens)
        if self.spent_usd + worst > self.max_usd:
            raise BudgetExceeded(f"cap ${self.max_usd:.2f}: spent ${self.spent_usd:.4f}, this call could cost up to ${worst:.4f}")
        send = self._transport or self._sdk_transport()
        t0 = time.perf_counter()
        text, n_in, n_out = send(system, prompt, temperature, max_tokens)
        latency = round(time.perf_counter() - t0, 3)
        self.calls += 1
        return {"text": text, "input_tokens": int(n_in), "output_tokens": int(n_out), "model": self.model, "latency_s": latency}

    def _sdk_transport(self) -> Transport:
        if self.provider == "anthropic":
            return self._anthropic_transport()
        return self._openai_transport()

    def _anthropic_transport(self) -> Transport:
        key = self._api_key or os.environ.get("ANTHROPIC_API_KEY") or ""
        token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or ""
        if not (key or token):
            raise MissingCredentials("set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN), or replay a cassette")
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise LLMError("install the llm extra: pip install 'fraudkernel[llm]'") from exc
        base = self.base_url or os.environ.get("ANTHROPIC_BASE_URL") or None
        client = anthropic.Anthropic(api_key=key or None, auth_token=None if key else token, base_url=base)

        def send(system: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, int, int]:
            kw: dict[str, Any] = {"system": system} if system else {}
            r = client.messages.create(
                model=self.model, max_tokens=max_tokens,  # current Claude models take no temperature
                messages=[{"role": "user", "content": prompt}], **kw,
            )  # fmt: skip
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            return text, r.usage.input_tokens, r.usage.output_tokens

        return send

    def _openai_transport(self) -> Transport:
        key = self._api_key or os.environ.get("OPENAI_API_KEY") or ""
        if not key:
            raise MissingCredentials("set OPENAI_API_KEY (or pass api_key), or replay a cassette")
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise LLMError("install the llm extra: pip install 'fraudkernel[llm]'") from exc
        client = openai.OpenAI(api_key=key, base_url=self.base_url)

        def send(system: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, int, int]:
            msgs: list[Any] = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            r = client.chat.completions.create(model=self.model, messages=msgs, temperature=temperature, max_tokens=max_tokens)
            u = r.usage
            return r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)

        return send


def extract_json(text: str) -> Any:
    """Parse the first JSON array or object in ``text`` (models often wrap it in prose or a code fence)."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found in the model answer")
