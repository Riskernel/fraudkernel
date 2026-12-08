"""The reason-code table: ordered patterns that turn a feature name into a stable code and a plain description."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["ReasonTable", "ReasonTableRule", "default_code"]

_MAX_PATTERN = 200
_MAX_UNBOUNDED = 4  # '*' and '+' repeats in one pattern: many of them in a row backtrack polynomially


def _unsafe_reason(pattern: str) -> str | None:
    """Why a pattern may backtrack badly, or None. Rejects quantified groups, backreferences, lookarounds and many
    unbounded repeats; plain literals, classes, anchors, alternation and bounded repeats all pass.

    Patterns arrive from a bundle file and are searched against feature names, so this is a guard against a hostile or
    careless file, not a general regular expression analyser."""
    in_class = False
    unbounded = 0
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            nxt = pattern[i + 1 : i + 2]
            if not in_class and nxt and (nxt.isdigit() and nxt != "0"):
                return "backreferences are not allowed"
            i += 2
            continue
        if in_class:
            in_class = ch != "]"
        elif ch == "[":
            in_class = True
            if pattern[i + 1 : i + 2] == "^":
                i += 1
            if pattern[i + 1 : i + 2] == "]":
                i += 1
        elif ch == "(":
            if pattern[i + 1 : i + 2] == "?" and pattern[i + 2 : i + 3] != ":":
                return "only plain (...) and (?:...) groups are allowed"
        elif ch == ")":
            if pattern[i + 1 : i + 2] in ("*", "+", "{"):
                return "a repeated group is not allowed"
        elif ch in "*+":
            unbounded += 1
        i += 1
    if unbounded > _MAX_UNBOUNDED:
        return f"more than {_MAX_UNBOUNDED} unbounded repeats"
    return None


def default_code(feature: str) -> str:
    """The fallback code for a feature with no table entry: its name in UPPER_SNAKE_CASE."""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(feature)).strip("_").upper() or "UNKNOWN_FEATURE"


@dataclass(frozen=True)
class ReasonTableRule:
    """One table row: a regular expression searched in the feature name, the code and a description."""

    pattern: str
    code: str
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.pattern or len(self.pattern) > _MAX_PATTERN:
            raise ValueError(f"reason pattern must be 1 to {_MAX_PATTERN} characters")
        if not self.code:
            raise ValueError("reason code must not be empty")
        why = _unsafe_reason(self.pattern)
        if why:
            raise ValueError(f"reason pattern {self.pattern!r} is refused: {why}")
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"reason pattern {self.pattern!r} is not a valid regular expression: {exc}") from exc


class ReasonTable:
    """Ordered rules; the first pattern that matches a feature name (``re.search``) decides its code and description.

    A feature that matches nothing gets :func:`default_code` and no description, so every feature has a stable code.
    """

    def __init__(self, rules: Iterable[ReasonTableRule | Mapping[str, Any]] = ()) -> None:
        built = [r if isinstance(r, ReasonTableRule) else ReasonTableRule(**dict(r)) for r in rules]
        self.rules: tuple[ReasonTableRule, ...] = tuple(built)
        self._compiled = tuple((re.compile(r.pattern), r) for r in built)

    def __len__(self) -> int:
        return len(self.rules)

    def lookup(self, feature: str) -> tuple[str, str | None]:
        """The (code, description) for a feature name."""
        name = str(feature)
        for rx, rule in self._compiled:
            if rx.search(name):
                return rule.code, rule.description
        return default_code(name), None
