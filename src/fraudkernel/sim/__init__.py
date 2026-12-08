"""fraudkernel.sim: a synthetic fraud world with late, noisy, biased labels."""

from __future__ import annotations

from typing import Any

import pandas as pd

from fraudkernel.columns import FEATURE_COLUMNS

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


def make(scenario: str, seed: int = 0, n_events: int = 100_000, *, view: str = "full", **options: Any) -> pd.DataFrame:
    """Simulate ``n_events`` events of ``scenario``; same arguments give the identical frame.

    Scenarios: see :func:`list_scenarios`. ``options`` override any :class:`SimConfig` field,
    for example ``friendly_fraud_rate=0.01`` or ``horizon_days=365``.

    ``view="full"`` (default) returns every column, truth included. ``view="observable"`` returns only the
    feature columns plus ``observed_label`` and ``label_time``, so ``labels_as_of`` still works: nothing in it
    is known only to the simulator. See :mod:`fraudkernel.columns`.
    """
    if view not in ("full", "observable"):
        raise ValueError("view must be 'full' or 'observable'")
    cfg = SimConfig(scenario=scenario, seed=seed, n_events=n_events).with_overrides(**options)
    df = generate(cfg)
    if view == "observable":
        attrs = dict(df.attrs)
        df = df[["event_id", *FEATURE_COLUMNS, "observed_label", "label_time"]].copy()
        df.attrs.update(attrs)
    return df
