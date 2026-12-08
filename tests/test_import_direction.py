"""Layering guard: lower layers never import higher ones, and the optional extras stay optional.

Layers (a module may import only the same or a lower level):
  0 columns, _palette, schema
  1 sim, data, features, graph, seq, eval, explain, policy, _results
  2 detectors, baselines, audit, viz
  3 bench (and any bench runner module)
  4 cli and _cli_* modules
The package root `fraudkernel/__init__.py` is the public facade and is not layered.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "fraudkernel"
PKG = "fraudkernel"
OPTIONAL = "algo" + "gen"  # optional package, deleted from the public copy; nothing may import it
OPTIONAL_PATH = f"{PKG}.{OPTIONAL}"
LEVELS = {
    "columns": 0,
    "_palette": 0,
    "schema": 0,
    "sim": 1,
    "data": 1,
    "features": 1,
    "graph": 1,
    "seq": 1,
    "eval": 1,
    "explain": 1,
    "policy": 1,
    "_results": 1,
    "detectors": 2,
    "baselines": 2,
    "audit": 2,
    "viz": 2,
    "bench": 3,
    "serve": 3,
    "cli": 4,
    "mcp": 4,
}


def _level(top: str) -> int | None:
    if top in LEVELS:
        return LEVELS[top]
    if top.startswith("bench"):  # bench runner modules, e.g. benchrun
        return 3
    if top == "cli" or top.startswith("_cli"):
        return 4
    return None


def _tops() -> set[str]:
    return {
        p.stem if p.suffix == ".py" else p.name
        for p in SRC.iterdir()
        if p.name != "__init__.py" and (p.suffix == ".py" or (p.is_dir() and (p / "__init__.py").exists()))
    }


def _modules():
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC)
        if rel.parts[0] == OPTIONAL:
            continue
        parts = list(rel.with_suffix("").parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        yield path, parts, is_pkg


def _targets(tree: ast.AST, parts: list[str], is_pkg: bool, tops: set[str]):
    """Yield (lineno, target module path as a list under fraudkernel) for every import."""
    pkg = parts if is_pkg else parts[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                p = a.name.split(".")
                if p[0] == PKG:
                    yield node.lineno, p[1:]
                elif p[0] == "ee":
                    yield node.lineno, ["ee"]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                keep = len(pkg) - (node.level - 1)
                base = pkg[:keep] if keep > 0 else []
                tail = node.module.split(".") if node.module else []
                full = base + tail
            else:
                p = (node.module or "").split(".")
                if p[0] == "ee":
                    yield node.lineno, ["ee"]
                    continue
                if p[0] != PKG:
                    continue
                full = p[1:]
            if full:
                yield node.lineno, full
            else:  # `from . import x` at the package root: x is a submodule or a root attribute
                for a in node.names:
                    yield node.lineno, [a.name] if a.name in tops else []


def test_every_import_respects_the_layers():
    tops = _tops()
    problems: list[str] = []
    for path, parts, _ in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        is_pkg = path.name == "__init__.py"
        me = parts[0] if parts else None  # None: the package root facade
        for lineno, target in _targets(tree, parts, is_pkg, tops):
            where = f"{path.relative_to(SRC.parent)}:{lineno}"
            if target and target[0] == "ee":
                problems.append(f"{where}: imports an 'ee' package")
                continue
            if target and target[0] == OPTIONAL:
                problems.append(f"{where}: imports the optional package {OPTIONAL_PATH}; refer to it only via find_spec")
                continue
            if me is None or not target:
                continue  # root facade, or an import of the package root itself (e.g. __version__)
            ttop = target[0]
            if ttop not in tops:
                continue  # an attribute of the root, not a submodule
            mylvl, tlvl = _level(me), _level(ttop)
            if mylvl is None:
                problems.append(f"{where}: top-level module '{me}' is not in a layer; add it to LEVELS in this test")
                continue
            if tlvl is None:
                problems.append(f"{where}: imported top-level module '{ttop}' is not in a layer; add it to LEVELS in this test")
                continue
            if tlvl > mylvl:
                problems.append(f"{where}: {me} (level {mylvl}) imports {ttop} (level {tlvl}), which is higher")
            if me == "schema" and ttop not in ("columns", "schema"):
                problems.append(f"{where}: schema may import only columns, not {ttop}")
            if me == "data" and ttop in ("detectors", "baselines") or (me == "data" and ttop.startswith("bench")):
                problems.append(f"{where}: data may not import {ttop}")
    assert not problems, "import-direction violations:\n" + "\n".join(problems)


def test_no_unplaced_top_level_subpackage():
    unplaced = sorted(t for t in _tops() if t != OPTIONAL and _level(t) is None)
    assert not unplaced, (
        f"new top-level module(s) {unplaced} are not in a layer: add each to LEVELS in tests/test_import_direction.py "
        "at the level that matches what it imports (0 base, 1 core, 2 detectors/audit/viz, 3 bench, 4 cli)"
    )


def test_optional_package_is_named_only_in_find_spec():
    """No module refers to the optional package except cli.py, and there only as the argument of find_spec."""
    problems: list[str] = []
    for path, _, _ in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        allowed: set[int] = set()
        if path.name == "cli.py" and path.parent == SRC:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "find_spec":
                    allowed.update(id(a) for a in node.args)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.startswith(OPTIONAL_PATH)
                and id(node) not in allowed
            ):
                problems.append(f"{path.relative_to(SRC.parent)}:{node.lineno}: names {OPTIONAL_PATH} outside find_spec")
    assert not problems, "\n".join(problems)
