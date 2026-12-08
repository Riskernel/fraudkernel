"""The paper contract run behind ``fraudkernel papers check <id>``.

One call to :func:`check_paper` loads the folder by path (nothing needs installing), then runs the steps in order, each
reported as pass, fail or skipped:

1. ``files``: detector.py, README.md, paper.yaml and CITATION.bib exist.
2. ``meta``: paper.yaml validates (:class:`~fraudkernel.bench.papers.PaperMeta`) and its id is the folder name.
3. ``citation``: CITATION.bib parses (entries, balanced braces, a title).
4. ``text_scan``: no held word and no banned dataset name anywhere in the folder (the paper's own data list is exempt from the
   dataset-name scan: a paper may have used a set that this repository never touches).
5. ``source_scan``: the detector code never serialises with an executable format.
6. ``import``: detector.py imports, defines ``Detector``, registers it under the id, and the names and paradigm agree.
7. ``contract``: fit and score on a 20,000 event simulator world return one finite score per row.
8. ``determinism``: a second fresh detector gives identical scores.
9. ``save_load``: only json, txt, npz or safetensors files are written, and a loaded detector scores identically.
10. ``speed``: the whole run took under 60 seconds.

``detector.py`` may import sibling modules of its folder with relative imports (``from . import helpers``).
"""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import importlib.util
import re
import sys
import tempfile
import time
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .papers import PaperMeta

__all__ = ["CheckReport", "CheckStep", "check_paper"]

TIME_LIMIT_S = 60.0
WORLD = {"scenario": "cnp_card_testing", "seed": 0, "n_events": 20_000}
ALLOWED_SAVE_SUFFIXES = {".json", ".txt", ".npz", ".safetensors"}
_NAMESPACE = "_fraudkernel_paper_check"
_TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".bib", ".txt", ".toml", ".json", ".cfg", ".csv", ".ipynb"}
_MAX_SCAN_BYTES = 2_000_000
# The patterns are assembled at run time so this file never spells a prohibited claim word out.
_HELD = re.compile(
    "|".join(
        [
            r"\bpat" + r"ent(s|ed)?\b",
            r"riskernel\s*(?:\u2122|\u00ae|&trade;|&reg;|\(tm\)|\(r\))",
        ]
    ),
    re.IGNORECASE,
)
_BANNED_DATA = re.compile(
    "|".join([r"\bie" + r"ee[\s_-]*cis\b", r"\bb" + r"af\b", r"\bellip" + r"tic\b", "bank " + "account " + "fraud"]),
    re.IGNORECASE,
)
_SERIALISERS = {
    "pick" + "le",
    "c" + "Pickle",
    "_pick" + "le",
    "job" + "lib",
    "cloud" + "pickle",
    "di" + "ll",
    "mar" + "shal",
    "she" + "lve",
}
_SERIAL_CALLS = {"torch.save", "torch.load", "pd.read_" + "pickle", "pandas.read_" + "pickle"}


@dataclass
class CheckStep:
    """One step of the contract run."""

    name: str
    status: str  # pass | fail | skip
    detail: str = ""


@dataclass
class CheckReport:
    """The outcome of :func:`check_paper`. ``ok`` is true when no step failed."""

    paper_id: str
    steps: list[CheckStep] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    missing_module: str | None = None  # set when detector.py could not import because a library is not installed

    @property
    def ok(self) -> bool:
        return all(s.status != "fail" for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper": self.paper_id,
            "ok": self.ok,
            "exit_code": 0 if self.ok else 3,
            "seconds": round(self.seconds, 2),
            "missing_module": self.missing_module,
            "warnings": list(self.warnings),
            "steps": [{"name": s.name, "status": s.status, "detail": s.detail} for s in self.steps],
        }


class _Stop(Exception):
    """Raised by a step to say what failed; the runner records it and skips the steps that depend on this one."""


def _parse_bib(text: str) -> list[str]:
    """Entry keys of a BibTeX file; raises ValueError when it does not parse minimally."""
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text)
    if not keys:
        raise ValueError("no BibTeX entry found (expected @article{key, ...})")
    if text.count("{") != text.count("}"):
        raise ValueError("unbalanced braces")
    entries = re.split(r"(?m)^\s*@", text)[1:]
    for e in entries:
        if not re.search(r"(?i)\btitle\s*=", e):
            raise ValueError("an entry has no title field")
    return keys


def _scan_files(folder: Path) -> list[Path]:
    out = []
    for f in sorted(folder.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts or f.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        if f.stat().st_size <= _MAX_SCAN_BYTES:
            out.append(f)
    return out


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def _source_problems(path: Path, rel: str) -> list[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return [f"{rel}: syntax error at line {exc.lineno}"]
    problems = []
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            mods = [node.module.split(".")[0]]
        lineno = getattr(node, "lineno", 0)
        problems += [f"{rel}:{lineno}: imports {m}, an executable serialisation format" for m in mods if m in _SERIALISERS]
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in _SERIAL_CALLS or name.endswith(".to_" + "pickle"):
                problems.append(f"{rel}:{node.lineno}: calls {name}")
            if name.endswith(".load") and name.split(".")[0] in ("np", "numpy"):
                for kw in node.keywords:
                    if kw.arg == "allow_" + "pickle" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                        problems.append(f"{rel}:{node.lineno}: {name} must not enable the executable format")
    return problems


def _drop_module(prefix: str) -> None:
    for name in [n for n in sys.modules if n == prefix or n.startswith(prefix + ".")]:
        del sys.modules[name]


def _import_detector(folder: Path, pid: str) -> Any:
    """Import ``<folder>/detector.py`` as a submodule of a synthetic package named after the folder."""
    if _NAMESPACE not in sys.modules:
        ns = types.ModuleType(_NAMESPACE)
        ns.__path__ = []
        sys.modules[_NAMESPACE] = ns
    pkg_name = f"{_NAMESPACE}.{pid}"
    _drop_module(pkg_name)
    spec = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
    spec.submodule_search_locations = [str(folder)]
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg
    return importlib.import_module(f"{pkg_name}.detector")


def check_paper(folder: Path, *, time_limit: float = TIME_LIMIT_S) -> CheckReport:
    """Run the contract on one paper folder. Never raises for a contract failure: the report says what failed."""
    folder = Path(folder)
    pid = folder.name
    rep = CheckReport(paper_id=pid)
    t0 = time.perf_counter()
    state: dict[str, Any] = {}

    def run(name: str, fn: Callable[[], str], needs: tuple[str, ...] = ()) -> None:
        bad = [n for n in needs if any(s.name == n and s.status != "pass" for s in rep.steps)]
        if bad:
            rep.steps.append(CheckStep(name, "skip", f"skipped because {', '.join(bad)} did not pass"))
            return
        try:
            rep.steps.append(CheckStep(name, "pass", fn()))
        except _Stop as exc:
            rep.steps.append(CheckStep(name, "fail", str(exc)))
        except ModuleNotFoundError as exc:
            rep.missing_module = (exc.name or "").split(".")[0] or None
            rep.steps.append(CheckStep(name, "fail", f"ModuleNotFoundError: {exc}"))
        except Exception as exc:  # noqa: BLE001 - a broken detector must produce a report, not a traceback
            rep.steps.append(CheckStep(name, "fail", f"{type(exc).__name__}: {exc}"))

    def files() -> str:
        missing = [f for f in ("paper.yaml", "CITATION.bib", "detector.py", "README.md") if not (folder / f).is_file()]
        if missing:
            raise _Stop(f"missing file(s): {', '.join(missing)}")
        return "paper.yaml, CITATION.bib, detector.py, README.md present"

    def meta() -> str:
        try:
            m = PaperMeta.from_yaml(folder / "paper.yaml")
        except ValueError as exc:
            raise _Stop(f"paper.yaml does not validate: {exc}") from exc
        if m.id != pid:
            raise _Stop(f"paper.yaml id {m.id!r} must equal the folder name {pid!r}")
        state["meta"] = m
        if m.is_placeholder:
            rep.warnings.append("paper.yaml still holds the template's placeholder values (title, authors or doi)")
        if not re.search(r"(?im)^#+\s*deviations", (folder / "README.md").read_text(encoding="utf-8")):
            rep.warnings.append("README.md has no 'Deviations and ambiguities' section")
        return f"{m.title!r} ({m.year}), paradigm {m.paradigm}"

    def citation() -> str:
        keys = _parse_bib((folder / "CITATION.bib").read_text(encoding="utf-8"))
        return f"{len(keys)} entr{'y' if len(keys) == 1 else 'ies'}"

    def text_scan() -> str:
        problems = []
        n = 0
        for f in _scan_files(folder):
            n += 1
            text = f.read_text(encoding="utf-8", errors="replace")
            rel = f.relative_to(folder).as_posix()
            held = sorted({m.group(0).lower() for m in _HELD.finditer(text)})
            if held:
                problems.append(f"{rel}: held word(s) {held}")
            scan = text
            if rel == "paper.yaml":  # the paper's own data list may name any set; this repository never reads it
                import yaml

                try:
                    data = yaml.safe_load(text)
                    if isinstance(data, dict):
                        data.pop("data_used_by_paper", None)
                        scan = yaml.safe_dump(data)
                except yaml.YAMLError:
                    pass
            banned = sorted({m.group(0).lower() for m in _BANNED_DATA.finditer(scan)})
            if banned:
                problems.append(f"{rel}: banned dataset name(s) {banned}")
        if problems:
            raise _Stop("; ".join(problems))
        return f"{n} text files clean"

    def source_scan() -> str:
        problems: list[str] = []
        for f in sorted(folder.rglob("*.py")):
            if "__pycache__" in f.parts or "tests" in f.relative_to(folder).parts:
                continue
            problems += _source_problems(f, f.relative_to(folder).as_posix())
        if problems:
            raise _Stop("; ".join(problems))
        return "no executable serialisation formats"

    def import_step() -> str:
        from ..detectors import BaseDetector
        from ..detectors import registry as reg

        m: PaperMeta = state["meta"]
        existing = reg._REGISTRY.get(pid)  # noqa: SLF001
        if existing is not None and not getattr(existing.factory, "__module__", "").startswith(_NAMESPACE):
            raise _Stop(f"the id {pid!r} is already a registered detector; pick another id")
        reg.unregister(pid)
        state["registered"] = True
        mod = _import_detector(folder, pid)
        cls = getattr(mod, "Detector", None)
        if cls is None:
            raise _Stop("detector.py must define a class named Detector")
        if not (isinstance(cls, type) and issubclass(cls, BaseDetector)):
            raise _Stop("Detector must be a subclass of fraudkernel.detectors.BaseDetector")
        entry = reg._REGISTRY.get(pid)  # noqa: SLF001
        if entry is None or entry.factory is not cls:
            raise _Stop(f"Detector must be registered under the folder name: decorate it with @register({pid!r})")
        if cls.name != pid:
            raise _Stop(f"Detector.name is {cls.name!r}; it must equal the folder name {pid!r}")
        if cls.paradigm not in m.class_paradigm():
            raise _Stop(f"Detector.paradigm is {cls.paradigm!r} but paper.yaml says {m.paradigm!r}")
        state["cls"] = cls
        return f"Detector registered as {pid!r}, paradigm {cls.paradigm}"

    def _scores(det: Any) -> np.ndarray:
        out = det.fit(state["train"])
        if out is None:
            raise _Stop("fit must return the detector (return self)")
        return np.asarray(det.score(state["score"]), dtype="float64")

    def contract() -> str:
        from .. import bench
        from ..detectors import build_views, get

        task = bench.load(WORLD["scenario"], WORLD["seed"], n_events=WORLD["n_events"])
        try:
            train, score = build_views(task, state["cls"].requires, include_raw=True, use_labels=True)
        except NotImplementedError as exc:
            raise _Stop(f"the views this detector requires are not available yet: {exc}") from exc
        state["train"], state["score"] = train, score
        det = get(pid)
        s = _scores(det)
        n = len(score.events)
        if s.shape != (n,):
            raise _Stop(f"score returned shape {s.shape}; expected ({n},), one score per row")
        bad = int((~np.isfinite(s)).sum())
        if bad:
            raise _Stop(f"{bad} of {n} scores are not finite (NaN or infinite)")
        state["det"], state["scores"] = det, s
        return f"{n} test rows scored on {WORLD['n_events']} simulated events, all finite"

    def determinism() -> str:
        from ..detectors import get

        s2 = _scores(get(pid))
        if not np.array_equal(state["scores"], s2):
            raise _Stop(
                f"a second fresh fit gave different scores (max abs difference {float(np.abs(state['scores'] - s2).max()):.3g})"
            )
        return "two fresh fits give identical scores"

    def save_load() -> str:
        from ..detectors import BaseDetector

        with tempfile.TemporaryDirectory(prefix="fk_paper_check_") as tmp:
            d = Path(tmp) / "model"
            state["det"].save(d)
            written = [p for p in d.rglob("*") if p.is_file()]
            odd = sorted({p.suffix or p.name for p in written if p.suffix not in ALLOWED_SAVE_SUFFIXES})
            if odd:
                raise _Stop(f"saved file type(s) {odd} are not allowed; use {sorted(ALLOWED_SAVE_SUFFIXES)}")
            for p in written:
                if p.suffix == ".npz":
                    with np.load(p) as z:  # the default refuses object arrays
                        for k in z.files:
                            _ = z[k]
            loaded = BaseDetector.load(d)
            s3 = np.asarray(loaded.score(state["score"]), dtype="float64")
        if not np.array_equal(state["scores"], s3):
            raise _Stop("a loaded detector scores differently from the one that was saved")
        suffixes = ", ".join(sorted({p.suffix for p in written}))
        return f"{len(written)} file(s) saved ({suffixes}); the loaded detector scores identically"

    def speed() -> str:
        took = time.perf_counter() - t0
        if took > time_limit:
            raise _Stop(f"the run took {took:.1f} s, over the {time_limit:.0f} s limit")
        return f"{took:.1f} s of {time_limit:.0f} s"

    try:
        run("files", files)
        run("meta", meta, ("files",))
        run("citation", citation, ("files",))
        run("text_scan", text_scan, ("files",))
        run("source_scan", source_scan, ("files",))
        run("import", import_step, ("files", "meta", "source_scan"))
        run("contract", contract, ("import",))
        run("determinism", determinism, ("contract",))
        run("save_load", save_load, ("contract",))
        run("speed", speed)
    finally:
        from ..detectors import registry as reg

        if state.get("registered"):
            reg.unregister(pid)
        _drop_module(f"{_NAMESPACE}.{pid}")
        rep.seconds = time.perf_counter() - t0
    return rep
