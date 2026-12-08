"""Point-in-time entity-resolution rings and 2-hop graph risk features.

Every query and feature for an event at time ``t`` reads only events, labels and identity attributes with timestamps
strictly earlier than ``t``. Super-nodes (such as carrier NAT IPs or public kiosks whose trailing degree exceeds
``max_entity_degree``) are excluded from ring linking and 2-hop fraud propagation so unrelated honest customers do not
collapse into one giant component.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..features.schema import to_seconds
from ..schema import EntityAttribute
from ._core import entity_keys, prior_in_group, time_ranks, to_t_seconds
from .index import GraphIndex

_KEY_DTYPE = np.dtype([("g", "<i8"), ("t", "<f8")])


def _make_keys(group: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Build exact lexicographic ``(int64, float64)`` search keys without float64 packing loss."""
    keys = np.empty(len(group), dtype=_KEY_DTYPE)
    keys["g"] = group
    keys["t"] = ts
    return keys


__all__ = [
    "DEFAULT_LONG_WINDOW",
    "DEFAULT_MAX_ENTITY_DEGREE",
    "DEFAULT_SHORT_WINDOW",
    "DEFAULT_TRAILING_WINDOW",
    "RING_FEATURE_COLUMNS",
    "RingMembership",
    "RingResolver",
    "ring_features",
]

DEFAULT_TRAILING_WINDOW = 30 * 86_400.0
DEFAULT_SHORT_WINDOW = 3_600.0
DEFAULT_LONG_WINDOW = 7 * 86_400.0
DEFAULT_MAX_ENTITY_DEGREE = 50
_DEFAULT_LINK_KINDS: tuple[str, ...] = ("device", "ip", "counterparty")

RING_FEATURE_COLUMNS: tuple[str, ...] = (
    "is_new_device_for_account",
    "is_new_counterparty_for_account",
    "device_ring_accounts",
    "ip_ring_accounts",
    "counterparty_ring_accounts",
    "ring_2hop_known_fraud",
    "account_burst_ratio",
    "counterparty_fan_in_burst_ratio",
    "ring_shared_attr_degree",
)


@dataclass(frozen=True)
class RingMembership:
    """Connected-component assignment for accounts strictly before ``as_of_time``."""

    account_ids: np.ndarray  # int64 sorted distinct account ids
    ring_ids: np.ndarray  # int64 canonical ring id (minimum account_id in each component)
    ring_sizes: np.ndarray  # int64 component size per account in account_ids
    as_of_time: float

    def ring_of(self, account_ids: Any) -> np.ndarray:
        """Canonical ring id for each account id, or -1 when the account was not seen before ``as_of_time``."""
        q = np.asarray(account_ids, dtype="int64")
        if self.account_ids.size == 0:
            return np.full(q.shape, -1, dtype="int64")
        pos = np.minimum(np.searchsorted(self.account_ids, q), self.account_ids.size - 1)
        return np.where((q >= 0) & (self.account_ids[pos] == q), self.ring_ids[pos], -1).astype("int64")

    def size_of(self, account_ids: Any) -> np.ndarray:
        """Component size for each account id (1 for an unseen account)."""
        q = np.asarray(account_ids, dtype="int64")
        if self.account_ids.size == 0:
            return np.ones(q.shape, dtype="int64")
        pos = np.minimum(np.searchsorted(self.account_ids, q), self.account_ids.size - 1)
        return np.where((q >= 0) & (self.account_ids[pos] == q), self.ring_sizes[pos], 1).astype("int64")

    def members_of(self, account_id: int) -> np.ndarray:
        """All account ids in the same ring as ``account_id`` (sorted), or empty when unseen."""
        rid = int(self.ring_of(np.array([account_id], dtype="int64"))[0])
        if rid < 0:
            return np.zeros(0, dtype="int64")
        return self.account_ids[self.ring_ids == rid]

    def summary(self) -> dict[str, int]:
        """Counts of accounts, distinct rings, multi-account rings and the largest ring."""
        if self.account_ids.size == 0:
            return {"n_accounts": 0, "n_rings": 0, "multi_account_rings": 0, "largest_ring": 0}
        _, idx = np.unique(self.ring_ids, return_index=True)
        sizes = self.ring_sizes[idx]
        return {
            "n_accounts": int(self.account_ids.size),
            "n_rings": int(sizes.size),
            "multi_account_rings": int((sizes > 1).sum()),
            "largest_ring": int(sizes.max()),
        }


class _UnionFind:
    """Path-compressed disjoint-set forest with deterministic min-id roots."""

    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


class RingResolver:
    """Point-in-time connected-component entity resolver over shared devices, IPs, counterparties and identity hashes.

    Only events with ``event_time < t`` and attributes with ``first_seen < t`` participate. Any shared entity linked to
    more than ``max_entity_degree`` distinct accounts before ``t`` is treated as a super-node (for example carrier NAT
    or a popular merchant) and does not merge components.
    """

    def __init__(
        self,
        *,
        link_kinds: Sequence[str] = _DEFAULT_LINK_KINDS,
        max_entity_degree: int = DEFAULT_MAX_ENTITY_DEGREE,
        trailing_window: float | None = None,
    ) -> None:
        if max_entity_degree < 2:
            raise ValueError("max_entity_degree must be at least 2")
        if trailing_window is not None and trailing_window <= 0:
            raise ValueError("trailing_window must be positive")
        self.link_kinds = tuple(link_kinds)
        self.max_entity_degree = int(max_entity_degree)
        self.trailing_window = None if trailing_window is None else float(trailing_window)

    def as_of(
        self,
        events: pd.DataFrame,
        t: Any,
        *,
        attributes: Iterable[EntityAttribute] | None = None,
    ) -> RingMembership:
        """Resolve account rings strictly before ``t`` from ``events`` and optional hashed ``attributes``."""
        tsec = float(to_t_seconds(t))
        sec = to_seconds(events["event_time"])
        mask = sec < tsec
        if self.trailing_window is not None:
            mask &= sec >= tsec - self.trailing_window
        sub = events.loc[mask]

        acct_parts: list[np.ndarray] = []
        if len(sub):
            acc = sub["account_id"].to_numpy(dtype="int64")
            acct_parts.append(acc[acc >= 0])
        attr_groups: dict[tuple[str, str], set[int]] = defaultdict(set)
        if attributes is not None:
            for attr in attributes:
                if attr.entity_type != "account" or attr.entity_id < 0:
                    continue
                asec = float(to_t_seconds(attr.first_seen))
                if asec < tsec:
                    attr_groups[(attr.name, attr.value_hash)].add(int(attr.entity_id))
            if attr_groups:
                acct_parts.append(np.array([a for grp in attr_groups.values() for a in grp], dtype="int64"))

        if not acct_parts:
            empty = np.zeros(0, dtype="int64")
            return RingMembership(empty, empty, empty, tsec)
        accounts = np.unique(np.concatenate(acct_parts))
        if accounts.size == 0:
            empty = np.zeros(0, dtype="int64")
            return RingMembership(empty, empty, empty, tsec)

        uf = _UnionFind(int(accounts.size))

        if len(sub):
            acc = sub["account_id"].to_numpy(dtype="int64")
            acc_idx = np.searchsorted(accounts, np.where(acc >= 0, acc, 0))
            for kind in self.link_kinds:
                ek = entity_keys(sub, kind)
                ok = (ek >= 0) & (acc >= 0)
                if not ok.any():
                    continue
                ek_v, ai_v = ek[ok], acc_idx[ok]
                order = np.lexsort((ai_v, ek_v))
                ek_s, ai_s = ek_v[order], ai_v[order]
                uniq_pair = np.r_[True, (ek_s[1:] != ek_s[:-1]) | (ai_s[1:] != ai_s[:-1])]
                ek_u, ai_u = ek_s[uniq_pair], ai_s[uniq_pair]
                starts = np.flatnonzero(np.r_[True, ek_u[1:] != ek_u[:-1]])
                ends = np.r_[starts[1:], ek_u.size]
                deg = ends - starts
                good = np.flatnonzero((deg >= 2) & (deg <= self.max_entity_degree))
                for g in good:
                    s0, s1 = int(starts[g]), int(ends[g])
                    anchor = int(ai_u[s0])
                    for pos in range(s0 + 1, s1):
                        uf.union(anchor, int(ai_u[pos]))

        for grp in attr_groups.values():
            if 2 <= len(grp) <= self.max_entity_degree:
                members = sorted(grp)
                anchor = int(np.searchsorted(accounts, members[0]))
                for m in members[1:]:
                    uf.union(anchor, int(np.searchsorted(accounts, m)))

        roots = np.array([uf.find(i) for i in range(accounts.size)], dtype="int64")
        ring_ids = accounts[roots]
        _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
        ring_sizes = counts[inv].astype("int64")
        return RingMembership(accounts, ring_ids, ring_sizes, tsec)


def _trailing_distinct_other(
    ent_keys: np.ndarray,
    acc_ids: np.ndarray,
    t: np.ndarray,
    window: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row count of distinct accounts and distinct OTHER accounts on ``ent_keys`` in ``[t - window, t)``.

    Vectorised O(n log n) via interval-sweep ``searchsorted`` on exact ``(int64, float64)`` structured keys so
    large entity counts and long time spans never lose timestamp precision. Returns ``(total_distinct, other_distinct)``
    where rows with ``ent_keys < 0`` get ``(0, NaN)``.
    """
    n = len(t)
    valid = (ent_keys >= 0) & (acc_ids >= 0)
    if not valid.any():
        return np.zeros(n, dtype="int64"), np.full(n, np.nan, dtype="float64")

    ev = ent_keys[valid]
    av = acc_ids[valid]
    tv = t[valid]
    order = np.lexsort((tv, av, ev))
    es, as_, ts = ev[order], av[order], tv[order]
    same = np.r_[False, (es[1:] == es[:-1]) & (as_[1:] == as_[:-1])]
    prev = np.where(same, np.r_[-np.inf, ts[:-1]], -np.inf)
    start = np.maximum(ts, prev + window)
    end = ts + window

    skey = np.sort(_make_keys(es, start))
    ekey = np.sort(_make_keys(es, end))
    q = _make_keys(ent_keys, t)
    total = (np.searchsorted(skey, q, side="left") - np.searchsorted(ekey, q, side="left")).astype("int64")
    total = np.where(ent_keys >= 0, total, 0)

    # Check whether the row's own (entity, account) pair was active in [t - window, t).
    # Because (es, as_, ts) is already lex-sorted, dense pair_id with ts is already in sorted key order.
    pair_id = np.cumsum(~same, dtype="int64") - 1
    pkey = _make_keys(pair_id, ts)
    self_cnt = np.searchsorted(pkey, pkey, side="left") - np.searchsorted(pkey, _make_keys(pair_id, ts - window), side="left")
    has_self = np.zeros(n, dtype=bool)
    has_self[np.flatnonzero(valid)[order]] = self_cnt > 0

    other = np.where(ent_keys >= 0, np.maximum(total - has_self.astype("int64"), 0).astype("float64"), np.nan)
    return total, other


def _window_counts(group: np.ndarray, t: np.ndarray, window: float) -> np.ndarray:
    """Strictly earlier event count in ``[t - window, t)`` for each row's group (NaN when group < 0)."""
    n = len(t)
    valid = group >= 0
    out = np.full(n, np.nan, dtype="float64")
    if not valid.any():
        return out
    gv = group[valid]
    tv = t[valid]
    key = _make_keys(gv, tv)
    ks = np.sort(key)
    hi = np.searchsorted(ks, key, side="left")
    lo = np.searchsorted(ks, _make_keys(gv, tv - window), side="left")
    out[valid] = (hi - lo).astype("float64")
    return out


def _extract_fraud_label_times(
    events: pd.DataFrame,
    label_stream: pd.DataFrame | None,
) -> dict[int, np.ndarray]:
    """Map account_id -> sorted float64 arrival times of confirmed fraud labels (observed_label == 1)."""
    if label_stream is not None:
        if len(label_stream) == 0:
            return {}
        lbl_col = "label" if "label" in label_stream.columns else "observed_label"
        pos = label_stream.loc[(pd.to_numeric(label_stream[lbl_col], errors="coerce") == 1) & label_stream["label_time"].notna()]
        if len(pos) == 0:
            return {}
        if "account_id" in pos.columns:
            accts = pos["account_id"].to_numpy(dtype="int64")
        elif "event_id" in pos.columns and "event_id" in events.columns:
            ev_map = events.set_index("event_id")["account_id"]
            mapped = pos["event_id"].map(ev_map)
            ok = mapped.notna().to_numpy()
            pos = pos.loc[ok]
            accts = mapped.loc[ok].to_numpy(dtype="int64")
        else:
            return {}
        lt = to_seconds(pos["label_time"])
    elif "observed_label" in events.columns and "label_time" in events.columns:
        obs = pd.to_numeric(events["observed_label"], errors="coerce").to_numpy("float64")
        not_na = events["label_time"].notna().to_numpy()
        lt_all = np.where(not_na, to_seconds(events["label_time"]), np.nan)
        ok = (obs == 1.0) & not_na & np.isfinite(lt_all)
        if not ok.any():
            return {}
        accts = events["account_id"].to_numpy(dtype="int64")[ok]
        lt = lt_all[ok]
    else:
        return {}

    keep = (accts >= 0) & np.isfinite(lt)
    if not keep.any():
        return {}
    accts, lt = accts[keep], lt[keep]
    order = np.lexsort((lt, accts))
    accts, lt = accts[order], lt[order]
    starts = np.flatnonzero(np.r_[True, accts[1:] != accts[:-1]])
    ends = np.r_[starts[1:], accts.size]
    return {int(accts[s]): lt[s:e] for s, e in zip(starts, ends, strict=True)}


def _two_hop_known_fraud(
    t: np.ndarray,
    acc_ids: np.ndarray,
    ent_arrays: tuple[np.ndarray, ...],
    ent_totals: tuple[np.ndarray, ...],
    fraud_times: dict[int, np.ndarray],
    window: float,
    max_entity_degree: int,
) -> np.ndarray:
    """Count distinct OTHER accounts with an arrived fraud label in ``[t - window, t)`` sharing a non-supernode entity."""
    n = len(t)
    out = np.zeros(n, dtype="float64")
    if not fraud_times:
        return out

    tainted_accts = np.fromiter(fraud_times.keys(), dtype="int64")
    is_tainted_row = np.isin(acc_ids, tainted_accts)
    if not is_tainted_row.any():
        return out

    # For each link kind, build entity_key -> {tainted_acct: sorted_event_times}.
    ent_tainted: list[dict[int, dict[int, np.ndarray]]] = []
    candidate_mask = np.zeros(n, dtype=bool)
    t_idx = np.flatnonzero(is_tainted_row)
    t_acc = acc_ids[t_idx]
    t_sec = t[t_idx]

    for ek, tot in zip(ent_arrays, ent_totals, strict=True):
        mapping: dict[int, dict[int, list[float]]] = {}
        tek = ek[t_idx]
        ok = tek >= 0
        if ok.any():
            for e_val, a_val, ts_val in zip(tek[ok].tolist(), t_acc[ok].tolist(), t_sec[ok].tolist(), strict=True):
                mapping.setdefault(e_val, {}).setdefault(a_val, []).append(ts_val)
        sorted_map: dict[int, dict[int, np.ndarray]] = {
            e_val: {a_val: np.sort(np.asarray(ts_list, dtype="float64")) for a_val, ts_list in amap.items()}
            for e_val, amap in mapping.items()
        }
        ent_tainted.append(sorted_map)
        if sorted_map:
            keys_arr = np.fromiter(sorted_map.keys(), dtype="int64")
            candidate_mask |= (ek >= 0) & (tot <= max_entity_degree) & np.isin(ek, keys_arr)

    cand_rows = np.flatnonzero(candidate_mask)
    if cand_rows.size == 0:
        return out

    for i in cand_rows.tolist():
        ti = float(t[i])
        lo = ti - window
        self_a = int(acc_ids[i])
        seen: set[int] = set()
        for ek, tot, smap in zip(ent_arrays, ent_totals, ent_tainted, strict=True):
            e_val = int(ek[i])
            if e_val < 0 or int(tot[i]) > max_entity_degree:
                continue
            amap = smap.get(e_val)
            if not amap:
                continue
            for a_val, ev_ts in amap.items():
                if a_val == self_a or a_val in seen:
                    continue
                # Account touched entity strictly before ti and within [lo, ti).
                pos_e = int(np.searchsorted(ev_ts, ti, side="left"))
                if pos_e == 0 or ev_ts[pos_e - 1] < lo:
                    continue
                # Account had a fraud label arrive strictly before ti and within [lo, ti).
                lt = fraud_times[a_val]
                pos_l = int(np.searchsorted(lt, ti, side="left"))
                if pos_l > 0 and lt[pos_l - 1] >= lo:
                    seen.add(a_val)
        out[i] = float(len(seen))
    return out


def _shared_attribute_degree(
    acc_ids: np.ndarray,
    t: np.ndarray,
    attributes: Iterable[EntityAttribute] | None,
    *,
    max_entity_degree: int = DEFAULT_MAX_ENTITY_DEGREE,
) -> np.ndarray:
    """Per-row count of distinct OTHER accounts sharing a non-supernode hashed attribute strictly before ``t``.

    An attribute whose attached account count strictly before ``t`` exceeds ``max_entity_degree`` is treated as a
    super-node at ``t`` and excluded without leaking future attachments back to earlier timestamps.
    """
    n = len(t)
    out = np.zeros(n, dtype="float64")
    if attributes is None:
        return out
    by_attr: dict[tuple[str, str], dict[int, float]] = {}
    for attr in attributes:
        if attr.entity_type != "account" or attr.entity_id < 0:
            continue
        sec = float(to_t_seconds(attr.first_seen))
        if not np.isfinite(sec):
            continue
        key = (attr.name, attr.value_hash)
        cur = by_attr.setdefault(key, {})
        aid = int(attr.entity_id)
        if aid not in cur or sec < cur[aid]:
            cur[aid] = sec
    # Build account -> neighbor -> list of active intervals (ready, t_super] where ready = max(ta, tb).
    # For m > max_entity_degree, t_super is the (max_entity_degree)-th smallest first_seen; only accounts with
    # first_seen < t_super (at most max_entity_degree of them) can ever link before super-node cutoff, preventing O(m^2).
    links: dict[int, dict[int, list[tuple[float, float]]]] = {}
    has_finite_cutoff: set[int] = set()
    for amap in by_attr.values():
        m = len(amap)
        if m < 2:
            continue
        if m > max_entity_degree:
            ts_vals = np.fromiter(amap.values(), dtype="float64", count=m)
            t_super = float(np.partition(ts_vals, max_entity_degree)[max_entity_degree])
            items = [(aid, sec) for aid, sec in amap.items() if sec < t_super]
            if len(items) < 2:
                continue
        else:
            t_super = float("inf")
            items = list(amap.items())
        if np.isfinite(t_super):
            has_finite_cutoff.update(aid for aid, _ in items)
        for idx_a, (a_id, ta) in enumerate(items):
            for b_id, tb in items[idx_a + 1 :]:
                ready = ta if ta >= tb else tb
                links.setdefault(a_id, {}).setdefault(b_id, []).append((ready, t_super))
                links.setdefault(b_id, {}).setdefault(a_id, []).append((ready, t_super))
    if not links:
        return out
    fast_ready: dict[int, np.ndarray] = {}
    exact_nbrs: dict[int, list[list[tuple[float, float]]]] = {}
    for aid, nbrs in links.items():
        if aid not in has_finite_cutoff:
            fast_ready[aid] = np.sort(
                np.fromiter((min(r for r, _ in ivs) for ivs in nbrs.values()), dtype="float64", count=len(nbrs))
            )
        else:
            exact_nbrs[aid] = list(nbrs.values())
    linked_accts = np.fromiter(links.keys(), dtype="int64", count=len(links))
    cand = np.flatnonzero(np.isin(acc_ids, linked_accts))
    for i in cand.tolist():
        aid = int(acc_ids[i])
        ti = float(t[i])
        arr = fast_ready.get(aid)
        if arr is not None:
            out[i] = float(np.searchsorted(arr, ti, side="left"))
        else:
            out[i] = float(sum(1 for ivs in exact_nbrs[aid] if any(r < ti <= s for r, s in ivs)))
    return out


def ring_features(
    events: pd.DataFrame,
    graph_index: GraphIndex | None = None,
    *,
    label_stream: pd.DataFrame | None = None,
    attributes: Iterable[EntityAttribute] | None = None,
    trailing_window: float = DEFAULT_TRAILING_WINDOW,
    short_window: float = DEFAULT_SHORT_WINDOW,
    long_window: float = DEFAULT_LONG_WINDOW,
    max_entity_degree: int = DEFAULT_MAX_ENTITY_DEGREE,
) -> pd.DataFrame:
    """Vectorised point-in-time 1-hop/2-hop ring, novelty and velocity-burst features aligned to ``events.index``.

    Every feature at time ``t`` uses strictly earlier events (``< t``), strictly earlier label arrivals
    (``label_time < t`` in the trailing window) and strictly earlier identity attributes (``first_seen < t``).
    ``events`` may be in any row order. Passing ``graph_index`` reuses its precomputed edge statistics when aligned.
    """
    if len(events) == 0:
        return pd.DataFrame(columns=list(RING_FEATURE_COLUMNS), index=events.index, dtype="float64")
    if trailing_window <= 0 or short_window <= 0 or long_window <= 0:
        raise ValueError("windows must be positive")
    if max_entity_degree < 2:
        raise ValueError("max_entity_degree must be at least 2")

    if bool(events["event_time"].isna().any()):
        raise ValueError("event_time has missing values")
    t = to_seconds(events["event_time"])
    if np.isnan(t).any():
        raise ValueError("event_time has missing values")
    acc = events["account_id"].to_numpy(dtype="int64")
    dev_k = entity_keys(events, "device")
    ip_k = entity_keys(events, "ip")
    cp_k = entity_keys(events, "counterparty")

    if graph_index is not None and len(graph_index.events) == len(events):
        dev_prior = graph_index.edge_stats("device").n_prior
        cp_prior = graph_index.edge_stats("counterparty").n_prior
    else:
        rank, _ = time_ranks(t)
        zeros = np.zeros(len(events), dtype="float64")
        dev_pair = np.where((acc >= 0) & (dev_k >= 0), pd.factorize(pd.MultiIndex.from_arrays([acc, dev_k]))[0], -1)
        cp_pair = np.where((acc >= 0) & (cp_k >= 0), pd.factorize(pd.MultiIndex.from_arrays([acc, cp_k]))[0], -1)
        dev_prior = prior_in_group(dev_pair.astype("int64"), rank, zeros)["n"]
        cp_prior = prior_in_group(cp_pair.astype("int64"), rank, zeros)["n"]

    is_new_dev = np.where((acc >= 0) & (dev_k >= 0), (dev_prior == 0).astype("float64"), np.nan)
    is_new_cp = np.where((acc >= 0) & (cp_k >= 0), (cp_prior == 0).astype("float64"), np.nan)

    dev_tot, dev_other = _trailing_distinct_other(dev_k, acc, t, trailing_window)
    ip_tot, ip_other = _trailing_distinct_other(ip_k, acc, t, trailing_window)
    cp_tot, cp_other = _trailing_distinct_other(cp_k, acc, t, trailing_window)

    fraud_times = _extract_fraud_label_times(events, label_stream)
    two_hop = _two_hop_known_fraud(
        t, acc, (dev_k, ip_k, cp_k), (dev_tot, ip_tot, cp_tot), fraud_times, trailing_window, max_entity_degree
    )

    scale = short_window / long_window
    acc_short = _window_counts(acc, t, short_window)
    acc_long = _window_counts(acc, t, long_window)
    acc_burst = np.where(acc >= 0, acc_short / np.maximum(acc_long * scale, 1.0), np.nan)

    cp_short = _window_counts(cp_k, t, short_window)
    cp_long = _window_counts(cp_k, t, long_window)
    cp_burst = np.where(cp_k >= 0, cp_short / np.maximum(cp_long * scale, 1.0), np.nan)

    shared_attr = _shared_attribute_degree(acc, t, attributes, max_entity_degree=max_entity_degree)

    return pd.DataFrame(
        {
            "is_new_device_for_account": is_new_dev,
            "is_new_counterparty_for_account": is_new_cp,
            "device_ring_accounts": dev_other,
            "ip_ring_accounts": ip_other,
            "counterparty_ring_accounts": cp_other,
            "ring_2hop_known_fraud": two_hop,
            "account_burst_ratio": acc_burst,
            "counterparty_fan_in_burst_ratio": cp_burst,
            "ring_shared_attr_degree": shared_attr,
        },
        index=events.index,
        columns=list(RING_FEATURE_COLUMNS),
    )
