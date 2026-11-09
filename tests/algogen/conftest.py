from __future__ import annotations

import pytest

import fraudlab


@pytest.fixture(scope="session")
def frame():
    """A 60k-event card-testing world, the same one the recipe notebooks use."""
    return fraudlab.make("cnp_card_testing", seed=0, n_events=60_000)


@pytest.fixture(scope="session")
def small():
    return fraudlab.make("cnp_card_testing", seed=3, n_events=6_000)
