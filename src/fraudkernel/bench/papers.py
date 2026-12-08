"""The paper hub: what a paper folder is, how one is created, how the folders are listed.

A folder ``research/papers/<id>/`` holds ``paper.yaml`` (validated by :class:`PaperMeta`), ``CITATION.bib``, ``detector.py`` (a
class named ``Detector``, registered under the id), ``README.md`` and ``results/`` (result records written by
``fraudkernel bench run``). ``research/papers/_template/`` is the starting point that ``fraudkernel papers new`` copies.
The contract run (``fraudkernel papers check``) lives in :mod:`fraudkernel.bench.papers_check`.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..detectors.base import Paradigm

__all__ = [
    "ID_PATTERN",
    "PAPER_PARADIGMS",
    "PaperError",
    "PaperMeta",
    "find_root",
    "list_papers",
    "load_meta",
    "new_paper",
    "papers_dir",
]

PaperParadigm = Literal["tabular", "graph", "sequence", "rules", "anomaly", "drift"]
# The detector classes use the five-value Paradigm; a paper may also say "drift" (the plan's drift track), in which case
# the class names the model family it is built on (tabular unless it says otherwise).
PAPER_PARADIGMS: tuple[str, ...] = get_args(PaperParadigm)
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".bib", ".txt", ".toml", ".json", ".gitkeep", ""}
_SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache"}


class PaperError(ValueError):
    """A usage problem with the hub (bad id, folder exists, folder missing). The CLI maps it to exit code 2."""


class PaperMeta(BaseModel):
    """``paper.yaml``: the paper's identity and how this folder treats it."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="folder name, registered detector name and Detector.name: one lower-case identifier")
    title: str = Field(min_length=3)
    authors: list[str] = Field(min_length=1)
    year: int = Field(ge=1990, le=2100)
    venue: str = Field(min_length=2)
    doi: str | None = None
    arxiv: str | None = None
    paradigm: PaperParadigm
    data_used_by_paper: list[str] = Field(min_length=1, description="what the authors ran on; never needed here")
    data_used_here: list[str] = Field(min_length=1, description="what this folder runs on (simulator worlds, a loader fixture)")
    banned_data: Literal[False] = Field(description="always false: IEEE-CIS, BAF and Elliptic are never used")
    extras: list[str] = Field(default_factory=list, description="optional dependency groups, e.g. papers-torch")
    production_tradeoffs: str = Field(min_length=10)
    deviations: list[str] = Field(default_factory=list, description="every place this folder differs from the paper")
    verified: bool = Field(default=False, description="true only after a maintainer re-runs the full config")

    @field_validator("id")
    @classmethod
    def _id_shape(cls, v: str) -> str:
        if not ID_PATTERN.match(v):
            raise ValueError("must be lower-case letters, digits and underscores, starting with a letter (a Python name)")
        return v

    @field_validator("doi")
    @classmethod
    def _doi_shape(cls, v: str | None) -> str | None:
        if v is not None and not _DOI.match(v):
            raise ValueError("a doi looks like 10.1016/j.dss.2023.114037 (no https://doi.org/ prefix)")
        return v

    @model_validator(mode="after")
    def _has_identifier(self) -> PaperMeta:
        if not (self.doi or self.arxiv):
            raise ValueError("give a doi or an arxiv id")
        return self

    @property
    def is_placeholder(self) -> bool:
        """True while the template's stand-in values are still there (title, authors, doi)."""
        return bool(self.doi and self.doi.startswith("10.0000/")) or "Replace Me" in self.authors

    @classmethod
    def from_yaml(cls, path: str | Path) -> PaperMeta:
        """Read and validate a paper.yaml. A bad file raises pydantic's ``ValidationError`` (a ValueError)."""
        p = Path(path)
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"{p}: cannot read as YAML ({exc})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{p}: paper.yaml is a mapping of settings")
        return cls.model_validate(data)

    def class_paradigm(self) -> set[str]:
        """The values the detector class's own ``paradigm`` may take for this paper."""
        return set(get_args(Paradigm)) if self.paradigm == "drift" else {self.paradigm}


def find_root(start: Path | None = None) -> Path:
    """The repository root: the nearest folder (from ``start`` or the working directory upward) holding research/papers."""
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / "research" / "papers").is_dir():
            return d
    return here


def papers_dir(root: Path) -> Path:
    """``<root>/research/papers``."""
    return Path(root) / "research" / "papers"


def load_meta(folder: Path) -> PaperMeta:
    """The validated paper.yaml of one folder."""
    return PaperMeta.from_yaml(folder / "paper.yaml")


def _is_paper_folder(p: Path) -> bool:
    return p.is_dir() and not p.name.startswith(("_", ".")) and p.name != "tests"


def new_paper(root: Path, paper_id: str, paradigm: str) -> Path:
    """Copy the template into ``research/papers/<paper_id>/`` and fill the id and paradigm. Refuses to overwrite."""
    if not ID_PATTERN.match(paper_id):
        raise PaperError(f"paper id {paper_id!r} must be lower-case letters, digits and underscores, starting with a letter")
    if paradigm not in PAPER_PARADIGMS:
        raise PaperError(f"paradigm {paradigm!r} is not one of {list(PAPER_PARADIGMS)}")
    base = papers_dir(root)
    template = base / "_template"
    if not template.is_dir():
        raise PaperError(f"template folder not found: {template}")
    target = base / paper_id
    if target.exists():
        raise PaperError(f"{target} already exists; papers new never overwrites")
    shutil.copytree(template, target, ignore=shutil.ignore_patterns(*_SKIP_DIRS, "*.pyc"))
    class_paradigm = "tabular" if paradigm == "drift" else paradigm
    for f in sorted(target.rglob("*")):
        if f.is_file() and f.suffix in _TEXT_SUFFIXES:
            text = f.read_text(encoding="utf-8")
            new = text.replace("__CLASS_PARADIGM__", class_paradigm).replace("__PARADIGM__", paradigm).replace("__ID__", paper_id)
            if new != text:
                f.write_text(new, encoding="utf-8")
    return target


def list_papers(root: Path) -> list[dict[str, Any]]:
    """One dict per paper folder (sorted by id): id, title, year, paradigm, verified, number of result files, status."""
    base = papers_dir(root)
    rows: list[dict[str, Any]] = []
    for p in sorted(base.iterdir()) if base.is_dir() else []:
        if not _is_paper_folder(p):
            continue
        n_results = len(list((p / "results").glob("*.json"))) if (p / "results").is_dir() else 0
        try:
            m = load_meta(p)
        except ValueError as exc:
            rows.append(
                {
                    "id": p.name,
                    "title": None,
                    "year": None,
                    "paradigm": None,
                    "verified": None,
                    "results": n_results,
                    "status": f"invalid: {exc}".splitlines()[0],
                }
            )
            continue
        rows.append(
            {
                "id": p.name,
                "title": m.title,
                "year": m.year,
                "paradigm": m.paradigm,
                "verified": m.verified,
                "results": n_results,
                "status": "ok" if m.id == p.name else f"id {m.id!r} differs from the folder name",
            }
        )
    return rows
