"""Shared test helpers."""

from __future__ import annotations

import os

import pytest


def box_load_factor() -> float:
    """One-minute load average per CPU, never below 1: how oversubscribed this machine is right now."""
    return max(1.0, os.getloadavg()[0] / (os.cpu_count() or 1))


@pytest.fixture(scope="session")
def load_factor():
    """The function `box_load_factor`, for notebook-timing tests (see tests/algogen/test_notebooks.py)."""
    return box_load_factor
