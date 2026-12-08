"""Per-entity event histories as of each event, materialised lazily in padded arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS
from ..features.schema import to_seconds
from ..graph._core import group_runs, time_ranks

__all__ = ["DEFAULT_CATEGORICAL", "DEFAULT_NUMERIC", "ENTITY_COLUMNS", "SequenceBatch", "SequenceView"]

ENTITY_COLUMNS = ("account_id", "device_id", "ip_id", "counterparty_id", "referrer_id")
DEFAULT_NUMERIC = ("amount", "geo_km", "session_sec", "legacy_score")
DEFAULT_CATEGORICAL = ("event_type", "rail", "counterparty_type", "category")


@dataclass(frozen=True)
class SequenceBatch:
    """Padded histories for B scored events and a window of n positions (arrays share the first two axes).

    Position 0 is the oldest event of the window and position n-1 the most recent one, so a history shorter than n is padded
    on the LEFT and the last position always sits right before the scored event. ``mask`` is True at real events.

    * ``numeric`` (B, n, F) float32: the numeric fields of each history event; padding is 0, a missing value stays NaN.
    * ``categorical`` (B, n, C) int32: coded fields; code 0 is padding or a missing value (read the mask to tell them apart),
      real values are 1..K by the order in ``SequenceView.categories``.
    * ``gaps`` (B, n) float64: seconds since the previous history event of the same window; 0 for the oldest event and padding.
    * ``age`` (B, n) float64: seconds from each history event to the scored event; always above 0, 0 for padding.
    * ``event_ids`` (B, n) int64: the history events' ids, -1 for padding (for tracing and tests).
    """

    numeric: np.ndarray
    categorical: np.ndarray
    gaps: np.ndarray
    age: np.ndarray
    mask: np.ndarray
    event_ids: np.ndarray
    numeric_names: tuple[str, ...]
    categorical_names: tuple[str, ...]

    @property
    def lengths(self) -> np.ndarray:
        """Real history length of each row."""
        return self.mask.sum(axis=1)


class SequenceView:
    """For each scored event, the last events of the same entity that happened strictly before it.

    ``events`` is the history universe (the whole observable stream, in any row order). ``rows`` are the positions of the
    events to score (default: all). ``entity`` is the id column that groups histories (default ``account_id``); a row
    whose entity id is below 0 has an empty history. A history never contains the scored event, an event with the same
    timestamp, any later event, or any label: only observable fields are read (columns outside the schema's observable
    list raise ValueError).

    Construction sorts once, O(n log n), and stores two integers per scored row. Padded arrays are built per call of :meth:`batch`
    for the rows asked for (O(B * n * fields)), so a 2M-event stream never holds a 2M x 64 x fields array. A detector picks the
    window at batch time: ``batch(rows, n=10)`` gives the last 10 events.
    """

    def __init__(
        self,
        events: pd.DataFrame,
        entity: str = "account_id",
        n: int = 64,
        *,
        rows: np.ndarray | None = None,
        numeric: tuple[str, ...] | None = None,
        categorical: tuple[str, ...] | None = None,
    ) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        if entity not in ENTITY_COLUMNS:
            raise ValueError(f"entity must be one of {list(ENTITY_COLUMNS)}, got {entity!r}")
        num = tuple(c for c in DEFAULT_NUMERIC if c in events.columns) if numeric is None else tuple(numeric)
        cat = tuple(c for c in DEFAULT_CATEGORICAL if c in events.columns) if categorical is None else tuple(categorical)
        bad = [c for c in (entity, *num, *cat, "event_time") if c not in FEATURE_COLUMNS or c not in events.columns]
        if bad:
            raise ValueError(f"column(s) {bad} are not observable columns present in the events (a history holds no labels)")
        if "event_id" not in events.columns:
            raise ValueError("events need an event_id column")
        self.n = int(n)
        self.entity = entity
        self.numeric_names, self.categorical_names = num, cat
        self._t = to_seconds(events["event_time"])
        self._event_id = events["event_id"].to_numpy(dtype="int64")
        self._num = [events[c].to_numpy(dtype="float32", na_value=np.nan) for c in num]
        self.categories: dict[str, list[Any]] = {}
        self._cat: list[np.ndarray] = []
        for c in cat:
            s = events[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                self.categories[c] = list(s.cat.categories)
                codes = s.cat.codes.to_numpy().astype("int32") + 1
            else:
                uniq = np.unique(s.dropna().to_numpy())
                self.categories[c] = list(uniq)
                codes = np.where(
                    s.isna().to_numpy(), 0, np.searchsorted(uniq, s.fillna(uniq[0] if uniq.size else 0).to_numpy()) + 1
                )
            self._cat.append(codes.astype("int32"))
        ent = events[entity].to_numpy(dtype="int64")
        rank, _ = time_ranks(self._t)
        valid, order, gstart, rstart, _ = group_runs(ent, rank)
        self._sorted_rows = valid[order]  # event row at each sorted position
        n_ev = len(events)
        g_all = np.zeros(n_ev, dtype="int64")
        h_all = np.zeros(n_ev, dtype="int64")
        g_all[self._sorted_rows] = gstart
        h_all[self._sorted_rows] = rstart
        self.rows = np.arange(n_ev, dtype="int64") if rows is None else np.asarray(rows, dtype="int64")
        self._gstart, self._hi = g_all[self.rows], h_all[self.rows]

    def __len__(self) -> int:
        return int(self.rows.size)

    @property
    def lengths(self) -> np.ndarray:
        """Real history length of each scored row for the default window n (at most n)."""
        return np.minimum(self._hi - self._gstart, self.n)

    def batch(self, positions: np.ndarray | None = None, n: int | None = None) -> SequenceBatch:
        """Padded histories for some of the view's scored rows (``positions`` index the view, default all) with window ``n``."""
        w = self.n if n is None else int(n)
        if w < 1:
            raise ValueError("n must be at least 1")
        p = np.arange(len(self), dtype="int64") if positions is None else np.asarray(positions, dtype="int64")
        hi, gs = self._hi[p], self._gstart[p]
        pos = hi[:, None] - w + np.arange(w, dtype="int64")[None, :]
        mask = pos >= gs[:, None]
        ev = self._sorted_rows[np.where(mask, pos, 0)] if self._sorted_rows.size else np.zeros(pos.shape, dtype="int64")
        b = p.size
        numeric = np.zeros((b, w, len(self._num)), dtype="float32")
        for j, col in enumerate(self._num):
            numeric[:, :, j] = np.where(mask, col[ev], 0.0)
        categorical = np.zeros((b, w, len(self._cat)), dtype="int32")
        for j, col in enumerate(self._cat):
            categorical[:, :, j] = np.where(mask, col[ev], 0)
        t_hist = np.where(mask, self._t[ev], 0.0)
        age = np.where(mask, self._t[self.rows[p]][:, None] - t_hist, 0.0)
        gaps = np.zeros((b, w), dtype="float64")
        both = mask[:, 1:] & mask[:, :-1]
        gaps[:, 1:] = np.where(both, t_hist[:, 1:] - t_hist[:, :-1], 0.0)
        return SequenceBatch(
            numeric,
            categorical,
            gaps,
            age,
            mask,
            np.where(mask, self._event_id[ev], -1),
            self.numeric_names,
            self.categorical_names,
        )
