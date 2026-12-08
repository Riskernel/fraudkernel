"""Models are never pickled: no pickle-family imports or calls in the package, and saved detectors are text or JSON."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "fraudkernel"
BANNED_MODULES = {"pickle", "cPickle", "_pickle", "joblib", "cloudpickle", "dill", "marshal", "shelve"}
BANNED_CALLS = {"torch.save", "torch.load", "pd.read_pickle", "pandas.read_pickle"}


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def test_package_has_no_pickle_family_use():
    problems: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(SRC.parent)
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                mods = [node.module.split(".")[0]]
            problems += [f"{rel}:{node.lineno}: imports {m}" for m in mods if m in BANNED_MODULES]
            if isinstance(node, ast.Call):
                name = _dotted(node.func)
                if name in BANNED_CALLS or name.endswith(".to_pickle") or name.endswith(".read_pickle"):
                    problems.append(f"{rel}:{node.lineno}: calls {name}")
                if name in ("np.load", "numpy.load"):
                    for kw in node.keywords:
                        if kw.arg == "allow_pickle" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                            problems.append(f"{rel}:{node.lineno}: {name}(allow_pickle=...) is not False")
    assert not problems, "pickle-family use found:\n" + "\n".join(problems)


def _held(*parts: str) -> str:
    return "".join(parts)


# Built from fragments so this file never contains the held words itself.
_DYNAMIC_NAMES = ("pick" + "le", "job" + "lib", "di" + "ll", "cloud" + "pickle", "she" + "lve", "mar" + "shal")


def test_package_has_no_dynamic_pickle_family_import():
    """A text scan: import_module("<name>") and __import__("<name>") of a pickle-family module, in any quoting."""
    names = "|".join(re.escape(n) for n in _DYNAMIC_NAMES)
    pattern = re.compile(rf"""(?:import_module|__import__)\s*\(\s*[rbuf]*["'](?:{names})(?:["'.])""")
    problems = []
    for path in sorted(SRC.rglob("*.py")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                problems.append(f"{path.relative_to(SRC.parent)}:{i}: {line.strip()}")
    assert not problems, "dynamic pickle-family import found:\n" + "\n".join(problems)
    # the scan itself works: it flags a bad line and passes a clean one
    bad = _held("importlib.import_module(", '"', _DYNAMIC_NAMES[0], '")')
    assert pattern.search(bad) and pattern.search(_held("__import__('", _DYNAMIC_NAMES[1], ".x')"))
    assert not pattern.search('importlib.import_module("json")')


def test_saved_gradient_boosting_is_text_and_json_only(tmp_path):
    pytest.importorskip("lightgbm")
    from fraudkernel.detectors import TrainView, get

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = (X["a"] + rng.normal(scale=0.3, size=200) > 0).astype(int).to_numpy()
    det = get("gradient_boosting", n_estimators=10).fit(TrainView(pd.DataFrame(index=X.index), y, X, None))
    det.save(tmp_path / "gb")
    files = [p for p in (tmp_path / "gb").rglob("*") if p.is_file()]
    assert files, "save wrote nothing"
    assert all(p.suffix in {".txt", ".json"} for p in files), [p.name for p in files]
