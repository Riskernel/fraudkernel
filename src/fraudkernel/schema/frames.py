"""Frame checks: does a table have the columns, and only the columns, its role allows."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from ..columns import FEATURE_COLUMNS, IDENTIFIER_COLUMNS, LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS
from .errors import SchemaError
from .models import Event

__all__ = ["Role", "events_to_frame", "validate_frame"]

Role = Literal["observable", "train", "test"]
_ID_COLUMNS = ("account_id", "device_id", "ip_id", "counterparty_id")


def validate_frame(df: pd.DataFrame, role: Role) -> None:
    """Raise :class:`SchemaError` unless ``df`` is a valid frame for ``role``.

    * ``observable``: every ``FEATURE_COLUMNS`` column; no truth, review or ``label_as_of`` column. The late label
      stream (``observed_label``, ``label_time``) of the simulator's observable view is allowed.
    * ``train``: ``event_id``, the feature columns and a 0/1 ``label_as_of``; no truth or label-process column.
    * ``test``: ``event_id`` and the feature columns; no label or truth column of any kind.

    Extra columns that are not label or truth columns are allowed. The message lists every problem found.
    """
    if role not in ("observable", "train", "test"):
        raise SchemaError(f"unknown frame role {role!r}; use observable, train or test")
    problems: list[str] = []
    required = list(FEATURE_COLUMNS) if role == "observable" else [*IDENTIFIER_COLUMNS, *FEATURE_COLUMNS]
    if role == "train":
        required.append("label_as_of")
    missing = [c for c in required if c not in df.columns]
    if missing:
        problems.append(f"missing column(s) {missing}")
    # the simulator's observable view carries the late label stream (observed_label, label_time), so that role allows it
    label_process = ("label_source", "reviewed", "review_time") if role == "observable" else LABEL_PROCESS_COLUMNS
    forbidden = [*TRUTH_COLUMNS, *label_process, *(["label_as_of"] if role != "train" else [])]
    present = [c for c in forbidden if c in df.columns]
    if present:
        problems.append(f"column(s) {present} must not appear in a {role} frame (truth, label timing or label view)")
    if "amount" in df.columns:
        a = pd.to_numeric(df["amount"], errors="coerce")
        if bool(a.isna().any()) or bool((a.to_numpy(dtype="float64") < 0).any()):
            problems.append("amount must be numeric, non-null and >= 0")
    if "event_time" in df.columns and not (
        pd.api.types.is_datetime64_any_dtype(df["event_time"]) or pd.api.types.is_numeric_dtype(df["event_time"])
    ):
        problems.append("event_time must be datetimes or numeric seconds")
    for c in _ID_COLUMNS:
        if c in df.columns and not pd.api.types.is_integer_dtype(df[c]):
            problems.append(f"{c} must be an integer column")
    if "event_id" in df.columns and df["event_id"].duplicated().any():
        problems.append("event_id has duplicates")
    if role == "train" and "label_as_of" in df.columns and not set(pd.unique(df["label_as_of"])) <= {0, 1}:
        problems.append("label_as_of must be 0 or 1")
    if problems:
        raise SchemaError(f"invalid {role} frame: " + "; ".join(problems))


def events_to_frame(events: list[Event]) -> pd.DataFrame:
    """Typed events as a frame with ``event_id`` and the ``FEATURE_COLUMNS`` (extra keys fill the non-Event columns)."""
    rows = []
    for e in events:
        d = e.model_dump()
        extra = d.pop("extra")
        d.update({k: v for k, v in extra.items() if k in FEATURE_COLUMNS})
        rows.append({c: d.get(c) for c in ("event_id", *FEATURE_COLUMNS)})
    df = pd.DataFrame(rows, columns=["event_id", *FEATURE_COLUMNS])
    df["event_time"] = pd.to_datetime(df["event_time"])
    return df
