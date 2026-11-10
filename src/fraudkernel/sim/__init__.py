"""fraudkernel.sim: a synthetic fraud world with late, noisy, biased labels."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .config import DEFAULT_LABEL_SPECS, LabelSpec, SimConfig
from .core import SCENARIOS, generate, list_scenarios
from .costs import CostModel
from .export import export, to_csv, to_parquet
from .graph import degree, entity_edges, mule_chains
from .labels import labels_as_of

__all__ = [
    "CostModel", "DEFAULT_LABEL_SPECS", "LabelSpec", "SCENARIOS", "SimConfig", "degree",
    "entity_edges", "export", "labels_as_of", "list_scenarios", "make", "mule_chains", "to_csv",
    "to_parquet",
]  # fmt: skip


def make(scenario: str, seed: int = 0, n_events: int = 100_000, **options: Any) -> pd.DataFrame:
    """Simulate ``n_events`` events of ``scenario``; same arguments give the identical frame.

    Scenarios: see :func:`list_scenarios`. ``options`` override any :class:`SimConfig` field,
    for example ``friendly_fraud_rate=0.01`` or ``horizon_days=365``.
    """
    cfg = SimConfig(scenario=scenario, seed=seed, n_events=n_events).with_overrides(**options)
    return generate(cfg)
