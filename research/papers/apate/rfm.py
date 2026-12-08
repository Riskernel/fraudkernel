"""Intrinsic RFM features of the APATE method, computed from the account's own earlier events only.

For each of four levels (the account's whole history, the same counterparty, the same category, the same rail) and each of
three windows (1 hour, 1 day, 1 week) the module returns the Frequency (number of earlier events in the window), the
Monetary value (their total amount) and the Recency (seconds since the previous event at that level, capped at the window
length when there is none in the window), plus a FirstPurchase flag (no earlier event in the window at that level).

Everything is vectorised: the past events of a level are sorted once by (group, time) into one integer key and every query
is two binary searches on it. "Earlier" means strictly earlier at millisecond resolution, so events that share a
millisecond never see each other and an event never sees itself. Time is held in integer milliseconds so the comparison
is exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "LEVELS",
    "NO_LAST",
    "WINDOWS_MS",
    "WINDOW_NAMES",
    "EventArrays",
    "RfmIndex",
    "Stream",
    "feature_names",
]

HOUR_MS = 3_600_000
WINDOWS_MS: tuple[int, ...] = (HOUR_MS, 24 * HOUR_MS, 7 * 24 * HOUR_MS)
WINDOW_NAMES: tuple[str, ...] = ("Hour", "Day", "Week")
LEVELS: tuple[str, ...] = ("Global", "Counterparty", "Category", "Rail")
SPAN = 1 << 36  # milliseconds per group slot in the sort key (about 795 days); keys stay below 2**63 for up to 2**26 groups
NO_LAST = -(1 << 62)  # "no earlier event" marker for a last-event time
RAILS: tuple[str, ...] = ("card_cnp", "instant", "ach", "wire", "wallet")
_UNKNOWN_RAIL = 99


def rail_codes(rails: object) -> np.ndarray:
    """Integer code per rail name (a fixed vocabulary, so a history and a batch always agree; anything else maps to 99)."""
    lut = {r: i for i, r in enumerate(RAILS)}
    return np.fromiter((lut.get(str(r), _UNKNOWN_RAIL) for r in np.asarray(rails)), dtype="int64", count=len(np.asarray(rails)))


@dataclass(frozen=True)
class EventArrays:
    """The columns the detector reads, as plain arrays aligned row by row.

    ``counterparty`` is a type-coded node key (-1 when the event has no counterparty), ``category`` is the category code
    (-1 when the world has none), ``rail`` is a code from :data:`RAILS`, ``t_ms`` is integer milliseconds.
    """

    account: np.ndarray
    counterparty: np.ndarray
    category: np.ndarray
    rail: np.ndarray
    t_ms: np.ndarray
    amount: np.ndarray
    geo_km: np.ndarray

    def __len__(self) -> int:
        return int(self.t_ms.size)

    def take(self, rows: np.ndarray) -> EventArrays:
        return EventArrays(*(getattr(self, f)[rows] for f in self.__dataclass_fields__))  # type: ignore[arg-type]

    def level_values(self, level: str) -> np.ndarray:
        """Integer value of the event at an aggregation level; -1 means the event has no value there."""
        if level == "Global":
            return np.zeros(len(self), dtype="int64")
        if level == "Counterparty":
            return self.counterparty
        if level == "Category":
            return self.category
        if level == "Rail":
            return self.rail
        raise ValueError(f"unknown level {level!r}")


class Stream:
    """Events grouped by (account, level value) and sorted by time inside a group, answering "what happened strictly before".

    Events whose level value is -1 are left out (they have no group at this level).
    """

    def __init__(self, account: np.ndarray, level: np.ndarray, t_ms: np.ndarray, amount: np.ndarray, t0: int) -> None:
        ok = level >= 0
        account, level, t, amt = account[ok], level[ok], t_ms[ok] - t0, amount[ok]
        amt = np.where(
            np.isfinite(amt), amt, 0.0
        )  # one non-finite amount must not poison every later group of the cumulative sum
        self.t0 = int(t0)
        self.uacc = np.unique(account)
        self.ulvl = np.unique(level)
        pk = np.searchsorted(self.uacc, account) * max(self.ulvl.size, 1) + np.searchsorted(self.ulvl, level)
        self.upair = np.unique(pk)
        if self.upair.size >= (1 << 26):
            raise ValueError("too many (account, level) groups for the sort key")
        g = np.searchsorted(self.upair, pk).astype("int64")
        key = g * SPAN + np.clip(t, 0, SPAN - 1)
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        # running total inside each group only (one global running total would let events of other groups, in particular
        # later ones, change the rounding of a window sum by about 1e-10, which a tree split can see)
        self.cum = pd.Series(amt[order]).groupby(g[order], sort=False).cumsum().to_numpy(dtype="float64")

    def query(
        self, account: np.ndarray, level: np.ndarray, t_ms: np.ndarray, windows_ms: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Counts and amount totals of the stored events strictly before each query time, per window, and the last such time.

        Returns (count (n, w), total (n, w), last_ms (n,)); last_ms is :data:`NO_LAST` when the group has no earlier event.
        """
        nq, nw = account.size, len(windows_ms)
        cnt = np.zeros((nq, nw), dtype="float64")
        tot = np.zeros((nq, nw), dtype="float64")
        last = np.full(nq, NO_LAST, dtype="int64")
        if self.key.size == 0 or nq == 0:
            return cnt, tot, last
        ia = np.minimum(np.searchsorted(self.uacc, account), self.uacc.size - 1)
        il = np.minimum(np.searchsorted(self.ulvl, level), self.ulvl.size - 1)
        ok = (self.uacc[ia] == account) & (self.ulvl[il] == level) & (level >= 0)
        pk = ia * self.ulvl.size + il
        ip = np.minimum(np.searchsorted(self.upair, pk), self.upair.size - 1)
        ok &= self.upair[ip] == pk
        base = ip.astype("int64") * SPAN
        tq = np.clip(t_ms - self.t0, 0, SPAN - 1)
        hi = np.searchsorted(self.key, base + tq, side="left")
        first = np.searchsorted(self.key, base, side="left")  # first stored event of the query's group

        def before(i: np.ndarray) -> np.ndarray:  # total of the group's events at sorted positions first..i-1
            return np.where(i > first, self.cum[np.maximum(i - 1, 0)], 0.0)

        for w, win in enumerate(windows_ms):
            lo = np.searchsorted(self.key, base + np.clip(tq - win, 0, None), side="left")
            cnt[:, w] = np.where(ok, hi - lo, 0)
            tot[:, w] = np.where(ok, before(hi) - before(lo), 0.0)
        prev = np.maximum(hi - 1, 0)
        has = ok & (hi > 0) & (self.key[prev] >= base)
        last = np.where(has, self.key[prev] - base + self.t0, NO_LAST)
        return cnt, tot, last


def feature_names() -> list[str]:
    """Column names of :meth:`RfmIndex.features` in order."""
    names = [f"{lv}{kind}{w}" for lv in LEVELS for w in WINDOW_NAMES for kind in ("Frequency", "Amount", "Recency")]
    names += [f"{lv}FirstPurchase{w}" for lv in LEVELS for w in WINDOW_NAMES]
    names += ["Amount", "LogAmount", "AvgAmountWeekGlobal", "AvgAmountWeekCounterparty", "GeoKm"]
    return names


class RfmIndex:
    """The earlier events a scored batch can see (the history), plus the batch's own earlier rows."""

    def __init__(self, history: EventArrays | None) -> None:
        self.history = history
        self._streams: dict[str, Stream] = {}
        if history is not None and len(history):
            t0 = int(history.t_ms.min())
            for lv in LEVELS:
                self._streams[lv] = Stream(history.account, history.level_values(lv), history.t_ms, history.amount, t0)

    def features(self, ev: EventArrays, *, include_batch: bool = True) -> np.ndarray:
        """The RFM matrix (one row per event of ``ev``, columns :func:`feature_names`).

        With ``include_batch`` the batch's own earlier rows count as history besides ``history`` (training, where the batch is
        the stream). Without it only ``history`` is read, which must then hold every earlier event the rows should see.
        """
        n = len(ev)
        nw = len(WINDOWS_MS)
        win_s = np.array(WINDOWS_MS, dtype="float64") / 1000.0
        freq = np.zeros((len(LEVELS), n, nw))
        amt = np.zeros((len(LEVELS), n, nw))
        rec = np.zeros((len(LEVELS), n, nw))
        t0 = int(ev.t_ms.min()) if n else 0
        for k, lv in enumerate(LEVELS):
            vals = ev.level_values(lv)
            if include_batch:
                own = Stream(ev.account, vals, ev.t_ms, ev.amount, t0)
                c, s, last = own.query(ev.account, vals, ev.t_ms, WINDOWS_MS)
            else:
                c, s, last = np.zeros((n, nw)), np.zeros((n, nw)), np.full(n, NO_LAST, dtype="int64")
            if lv in self._streams:
                c2, s2, last2 = self._streams[lv].query(ev.account, vals, ev.t_ms, WINDOWS_MS)
                c, s, last = c + c2, s + s2, np.maximum(last, last2)
            freq[k], amt[k] = c, s
            gap = np.where(last == NO_LAST, np.inf, (ev.t_ms - last) / 1000.0)
            rec[k] = np.minimum(gap[:, None], win_s[None, :])
        blocks = []
        for k in range(len(LEVELS)):
            for w in range(nw):
                blocks += [freq[k, :, w], amt[k, :, w], rec[k, :, w]]
        blocks += [(freq[k, :, w] == 0).astype("float64") for k in range(len(LEVELS)) for w in range(nw)]
        week = nw - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            avg_global = np.where(freq[0, :, week] > 0, amt[0, :, week] / freq[0, :, week], 0.0)
            avg_cp = np.where(freq[1, :, week] > 0, amt[1, :, week] / freq[1, :, week], 0.0)
        blocks += [ev.amount, np.log1p(np.maximum(ev.amount, 0.0)), avg_global, avg_cp, ev.geo_km]
        return np.column_stack(blocks).astype("float64") if blocks else np.zeros((n, 0))
