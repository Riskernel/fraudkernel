"""Fixtures for the serve tests. The fitted detector is built once per session; scorers (which keep history) are built fresh."""

from __future__ import annotations

import pytest

from fraudkernel.schema import Event
from fraudkernel.serve import DetectorScorer, fit_demo_scorer
from fraudkernel.serve.replay import simulated_payloads


@pytest.fixture(scope="session")
def fitted() -> DetectorScorer:
    return fit_demo_scorer("cnp_card_testing", seed=1, n_events=3000)


@pytest.fixture(scope="session")
def payloads() -> list[dict]:
    return list(simulated_payloads("cnp_card_testing", 7, 1200, limit=80))


@pytest.fixture(scope="session")
def events(payloads: list[dict]) -> list[Event]:
    return [Event.model_validate(p) for p in payloads]


@pytest.fixture
def make_scorer(fitted: DetectorScorer):
    """A fresh scorer around the shared fitted detector: an empty incremental engine."""

    def _make() -> DetectorScorer:
        return DetectorScorer(
            fitted.detector,
            fitted.provider.fresh(),  # type: ignore[attr-defined]
            model_version=fitted.model_version,
            suggested_threshold=fitted.suggested_threshold,
        )

    return _make
