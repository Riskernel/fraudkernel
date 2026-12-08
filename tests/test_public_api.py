"""Every public name has a docstring, and every public function has full type hints."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

import fraudkernel

# modules whose ``__all__`` defines the public surface; modules that fail to import (optional extras) are skipped
MODULES = [
    "fraudkernel",
    "fraudkernel.sim",
    "fraudkernel.eval",
    "fraudkernel.features",
    "fraudkernel.explain",
    "fraudkernel.policy",
    "fraudkernel.baselines",
    "fraudkernel.schema",
    "fraudkernel.detectors",
    "fraudkernel.audit",
    "fraudkernel.cli",
]


def _public_callables():
    seen: set[int] = set()
    for m in MODULES:
        mod = importlib.import_module(m)
        names = getattr(mod, "__all__", None) or [n for n in vars(mod) if not n.startswith("_")]
        for n in names:
            obj = getattr(mod, n)
            if (inspect.isfunction(obj) or inspect.isclass(obj)) and id(obj) not in seen:
                seen.add(id(obj))
                yield f"{m}.{n}", obj


def _functions(qual: str, obj):
    if inspect.isclass(obj):
        for n, f in vars(obj).items():
            if inspect.isfunction(f) and (not n.startswith("_") or n == "__init__"):
                yield f"{qual}.{n}", f
    else:
        yield qual, obj


def test_py_typed_marker_ships():
    assert (Path(fraudkernel.__file__).parent / "py.typed").exists()


def test_every_public_name_has_a_docstring():
    missing = []
    for qual, obj in _public_callables():
        if not (obj.__doc__ or "").strip():
            missing.append(qual)
        if inspect.isclass(obj):
            missing += [q for q, f in _functions(qual, obj) if not q.endswith("__init__") and not (f.__doc__ or "").strip()]
    assert not missing, missing


def test_every_public_function_is_fully_type_hinted():
    bad = []
    for qual, obj in _public_callables():
        for q, f in _functions(qual, obj):
            sig = inspect.signature(f)
            unhinted = [
                p for p, v in sig.parameters.items() if p not in ("self", "cls") and v.annotation is inspect.Parameter.empty
            ]
            no_return = sig.return_annotation is inspect.Signature.empty and not q.endswith("__init__")
            if unhinted or no_return:
                bad.append(f"{q} {unhinted}{' return' if no_return else ''}")
    assert not bad, bad


def test_public_surface_is_not_empty():
    names = [q for q, _ in _public_callables()]
    assert len(names) > 30 and "fraudkernel.eval.bootstrap_ci" in names and "fraudkernel.audit.run_audit" in names


@pytest.mark.parametrize("mod", MODULES)
def test_all_entries_resolve(mod):
    m = importlib.import_module(mod)
    assert all(hasattr(m, n) for n in getattr(m, "__all__", []))
