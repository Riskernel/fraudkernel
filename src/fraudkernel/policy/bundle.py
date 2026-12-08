"""A policy bundle is data only: a YAML file read with ``yaml.safe_load`` and checked by a strict typed model.

There are no condition strings, expressions or rule language here: a bundle holds numbers, a fixed set of action names and
a table of feature-name patterns. The repository ships one demo bundle; a deployment keeps its own outside the code.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from ..explain import ReasonTable, ReasonTableRule

__all__ = [
    "MAX_BUNDLE_BYTES",
    "Decision",
    "DecisionRule",
    "PolicyBundle",
    "PolicyError",
    "ReasonRuleSpec",
    "demo_policy_path",
    "load_demo_policy",
    "load_policy",
]

MAX_BUNDLE_BYTES = 64 * 1024  # a bundle is a few dozen lines; anything larger is refused unread
_FILE = "policy.yaml"
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
Action = Literal["approve", "review", "step_up", "decline"]
Number = Annotated[StrictInt | StrictFloat, Field(allow_inf_nan=False)]


class PolicyError(ValueError):
    """A policy bundle that is missing, too large, not valid YAML or not valid against the bundle model."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DecisionRule(_Strict):
    """Scores at or above ``min_score`` get ``action`` (the highest matching threshold wins)."""

    min_score: Number
    action: Action


class ReasonRuleSpec(_Strict):
    """One reason-code table row: a regular expression searched in the feature name, a code and a description."""

    pattern: StrictStr
    code: StrictStr
    description: StrictStr | None = None

    @model_validator(mode="after")
    def _valid(self) -> ReasonRuleSpec:
        ReasonTableRule(self.pattern, self.code, self.description)  # raises ValueError on a bad pattern or empty code
        return self


class Decision(_Strict):
    """What to do with a score: the action and the threshold that triggered it (``None`` for the default action)."""

    action: Action
    threshold: float | None


class PolicyBundle(_Strict):
    """A validated policy bundle."""

    version: StrictStr
    decisions: list[DecisionRule] = Field(default_factory=list)
    default_action: Action = "approve"
    rule_params: dict[StrictStr, Number] = Field(default_factory=dict)
    reason_codes: list[ReasonRuleSpec] = Field(default_factory=list)

    @field_validator("version")
    @classmethod
    def _version(cls, v: str) -> str:
        if not _VERSION.fullmatch(v):
            raise ValueError("version must be 1 to 64 characters: letters, digits, '.', '_', '+' or '-'")
        return v

    @field_validator("decisions")
    @classmethod
    def _descending(cls, rules: list[DecisionRule]) -> list[DecisionRule]:
        for a, b in zip(rules, rules[1:], strict=False):
            if not a.min_score > b.min_score:
                raise ValueError("decisions must have strictly descending min_score")
        return rules

    def decide(self, score: float) -> Decision:
        """The action for a score: the first (highest) threshold the score reaches, else the default action."""
        s = float(score)
        if math.isnan(s):
            raise ValueError("cannot decide on a NaN score")
        for rule in self.decisions:
            if s >= rule.min_score:
                return Decision(action=rule.action, threshold=float(rule.min_score))
        return Decision(action=self.default_action, threshold=None)

    def reason_table(self) -> ReasonTable:
        """The bundle's reason-code table, ready for :func:`fraudkernel.explain.reason_codes`."""
        return ReasonTable(ReasonTableRule(r.pattern, r.code, r.description) for r in self.reason_codes)


def load_policy(path: str | Path) -> PolicyBundle:
    """Load a bundle from a YAML file, or from ``policy.yaml`` inside a directory. Raises :class:`PolicyError`."""
    p = Path(path)
    if p.is_dir():
        p = p / _FILE
    if not p.is_file():
        raise PolicyError(f"policy bundle not found: {p}")
    size = p.stat().st_size
    if size > MAX_BUNDLE_BYTES:
        raise PolicyError(f"policy bundle {p} is {size} bytes; the limit is {MAX_BUNDLE_BYTES}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise PolicyError(f"policy bundle {p} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyError(f"policy bundle {p} must be a mapping at the top level")
    try:
        return PolicyBundle.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"policy bundle {p} is invalid: {exc}") from exc


def demo_policy_path() -> Path:
    """Where the demo bundle shipped with the package lives."""
    return Path(__file__).parent / "demo" / _FILE


def load_demo_policy() -> PolicyBundle:
    """The shipped demo bundle (illustrative numbers, not a recommendation)."""
    return load_policy(demo_policy_path())
