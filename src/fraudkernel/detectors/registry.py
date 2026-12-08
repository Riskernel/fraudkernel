"""Detector registry: ``register`` a class or factory under a name, ``get`` an instance, ``list_detectors`` the catalogue.

Third-party packages can ship detectors through the entry-point group ``fraudkernel.detectors``; they are loaded lazily the
first time a name is looked up that is not built in, and any load failure is reported (a warning and
:func:`entry_point_errors`), never swallowed.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from typing import Any

from ..schema import Requirements
from .base import BaseDetector, Paradigm

__all__ = ["entry_point_errors", "get", "list_detectors", "register", "unregister"]

ENTRY_POINT_GROUP = "fraudkernel.detectors"


@dataclass(frozen=True)
class _Entry:
    factory: Callable[..., BaseDetector]
    paradigm: Paradigm
    requires: Requirements


_REGISTRY: dict[str, _Entry] = {}
_EP_ERRORS: list[str] = []
_EP_LOADED = False


def register(
    name: str, *, paradigm: Paradigm | None = None, requires: Requirements | None = None
) -> Callable[[Callable[..., BaseDetector]], Callable[..., BaseDetector]]:
    """Decorator: register a :class:`BaseDetector` subclass or a factory returning one under ``name``.

    For a class, ``paradigm`` and ``requires`` default to its class attributes; for a factory pass them here.
    """

    def deco(obj: Callable[..., BaseDetector]) -> Callable[..., BaseDetector]:
        if name in _REGISTRY:
            raise ValueError(f"detector {name!r} is already registered")
        par = paradigm or getattr(obj, "paradigm", None)
        req = requires if requires is not None else getattr(obj, "requires", None)
        if par is None or req is None:
            raise ValueError(f"detector {name!r}: pass paradigm= and requires= when registering a factory function")
        _REGISTRY[name] = _Entry(obj, par, req)
        return obj

    return deco


def unregister(name: str) -> None:
    """Remove a registered detector (used by tests that register temporary ones)."""
    _REGISTRY.pop(name, None)


def _discover() -> None:
    global _EP_LOADED
    if _EP_LOADED:
        return
    _EP_LOADED = True
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            obj = ep.load()
            if ep.name not in _REGISTRY:
                register(ep.name)(obj)
        except Exception as exc:  # noqa: BLE001 - reported below, never silent
            msg = f"entry point {ep.name!r} ({ep.value}) failed to load: {type(exc).__name__}: {exc}"
            _EP_ERRORS.append(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)


def entry_point_errors() -> list[str]:
    """Load failures of third-party detector entry points seen so far (discovers them first)."""
    _discover()
    return list(_EP_ERRORS)


def get(name: str, **params: Any) -> BaseDetector:
    """A new detector registered as ``name``, built with ``params``. Unknown names raise ``KeyError`` listing the known ones."""
    _import_builtins()
    if name not in _REGISTRY:
        _discover()
    if name not in _REGISTRY:
        raise KeyError(f"unknown detector {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name].factory(**params)


def list_detectors() -> list[dict[str, Any]]:
    """The catalogue: one dict per detector with ``name``, ``paradigm`` and ``requires`` (as plain values), sorted by name."""
    _import_builtins()
    _discover()
    return [{"name": n, "paradigm": e.paradigm, "requires": e.requires.model_dump()} for n, e in sorted(_REGISTRY.items())]


def _import_builtins() -> None:
    from . import baselines  # noqa: F401  (registers the reference detectors)
