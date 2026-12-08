"""A reason-table pattern is data from a bundle file, so patterns that can backtrack badly are refused at load."""

from __future__ import annotations

import time

import pytest

from fraudkernel.explain import ReasonTable, ReasonTableRule
from fraudkernel.policy import load_demo_policy

HOSTILE = [
    r"(a+)+$",
    r"(a*)*b",
    r"(a|aa)+$",
    r"(.*a){10}",
    r"(\w+\s?)+$",
    r"^(([a-z])+.)+[A-Z]([a-z])+$",
    r"(a)\1",
    r"(?=a)a",
    r"(?!a)b",
    r"(?<=a)b",
    r"(?P<x>a)(?P=x)",
    r".*.*.*.*.*x",
]
FINE = [
    r"_cnt_1h$",
    r"^(amount|log_amount)$",
    r"_cnt_(1h|24h)$",
    r"(?:amount|value)$",
    r"a{1,3}b",
    r"\(literal\)+",
    r"[()+*]+x",
    r"^[a-z_]+_distinct_[a-z_]+$",
]


@pytest.mark.parametrize("pattern", HOSTILE)
def test_backtracking_prone_patterns_are_refused(pattern):
    with pytest.raises(ValueError, match="reason pattern"):
        ReasonTableRule(pattern, "X")


@pytest.mark.parametrize("pattern", FINE)
def test_ordinary_patterns_are_accepted(pattern):
    ReasonTableRule(pattern, "X")


def test_a_refused_pattern_never_reaches_a_search():
    # the classic exponential case would take minutes on this name if it were ever compiled into a table
    started = time.perf_counter()
    with pytest.raises(ValueError):
        ReasonTable([{"pattern": r"(a+)+$", "code": "X"}])
    assert time.perf_counter() - started < 1.0


def test_the_demo_bundle_patterns_pass_the_check():
    table = load_demo_policy().reason_table()
    assert len(table) >= 1
