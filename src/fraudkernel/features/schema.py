"""Column-name contract between the simulator and the ML modules.

``fraudkernel.features``, ``fraudkernel.eval`` and ``fraudkernel.baselines`` read an event
table through a :class:`Schema`, so a renamed simulator column is a one-line change.
Entity columns (account, device, IP, beneficiary, merchant, ...) are auto-detected
as every column ending in ``_id`` except the event id and ground-truth columns
(``case_id`` names the fraud case an event belongs to, -1 for legit events), which
are never features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Schema:
    time: str = "event_time"
    amount: str = "amount"
    rail: str = "rail"
    is_fraud: str = "is_fraud"  # simulator ground truth
    observed: str = "observed_label"  # what the fraud team eventually sees (NaN = no label)
    label_time: str = "label_time"  # when that label arrives (NaN = never)
    typology: str = "typology"
    loss: str = "loss_usd"  # money actually lost per fraud event (victim payment once, not every mule hop)
    case: str = "case_id"
    hop: str = "hop"
    event_id: str = "event_id"
    exclude: tuple[str, ...] = ("event_id", "case_id")  # ground truth, never features

    def entity_columns(self, df: pd.DataFrame) -> list[str]:
        """Columns that name an entity (account, device, IP, ...): every ``*_id`` except ground-truth ids."""
        return [c for c in df.columns if c.endswith("_id") and c != self.event_id and c not in self.exclude]


DEFAULT_SCHEMA = Schema()


def to_seconds(s: pd.Series) -> np.ndarray:
    """Event or label time as float seconds (datetimes are converted, numbers pass through)."""
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    if pd.api.types.is_datetime64_any_dtype(s):
        arr = s.astype("datetime64[ns]").astype("int64").to_numpy().astype("float64") / 1e9
        if bool(s.isna().any()):
            arr = np.where(s.isna().to_numpy(), np.nan, arr)
        return arr
    return s.to_numpy(dtype="float64")
