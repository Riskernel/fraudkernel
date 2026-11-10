from __future__ import annotations

import pytest

import fraudkernel


@pytest.fixture(scope="session")
def frame():
    """A 60k-event card-testing world, the same one the recipe notebooks use."""
    return fraudkernel.make("cnp_card_testing", seed=0, n_events=60_000)


@pytest.fixture(scope="session")
def small():
    return fraudkernel.make("cnp_card_testing", seed=3, n_events=6_000)
