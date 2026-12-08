"""Shared small benchmark task for detector tests."""

from __future__ import annotations

import pytest

from fraudkernel import bench


@pytest.fixture(scope="session")
def task():
    """A small honest-split task: fast enough for unit tests, large enough to fit a model."""
    return bench.load("cnp_card_testing", 0, n_events=3000)
