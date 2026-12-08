"""Per-event graph queries equal the graph rebuilt as of each event's own time; ties, later events and labels change nothing."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from fraudkernel import bench
from fraudkernel.features.schema import to_seconds
from fraudkernel.graph import NODE_TYPES, EntityGraph, GraphIndex, GraphView, node_key
from fraudkernel.graph._core import entity_keys

SCENARIOS = ["cnp_card_testing", "app_scam_mules", "promo_abuse"]
KINDS = ["device", "ip", "counterparty", "merchant", "account"]
_CODE = {n: i for i, n in enumerate(NODE_TYPES)}


def _coarse(scenario: str) -> pd.DataFrame:
    """A simulated stream whose times are floored to the day, so many events share a timestamp."""
    s = bench.load(scenario, 0, n_events=3000).stream.copy()
    s["event_time"] = s["event_time"].dt.floor("D")
    return s


def _hand() -> pd.DataFrame:
    """Five events with ties: ids 1 and 2 share time 2.0; ids 3 and 4 share time 3.0."""
    return pd.DataFrame(
        {
            "event_id": [0, 1, 2, 3, 4],
            "event_time": [1.0, 2.0, 2.0, 3.0, 3.0],
            "account_id": [1, 2, 1, 1, 3],
            "device_id": [10, 10, 10, 10, 11],
            "ip_id": [-1, -1, -1, -1, -1],
            "counterparty_id": [-1, -1, -1, -1, 5],
            "counterparty_type": ["none", "none", "none", "none", "merchant"],
            "amount": [5.0, 7.0, 3.0, 1.0, 9.0],
        }
    )


def _expected(ev: pd.DataFrame, i: int, kind: str):
    """Brute force: rebuild the graph as of event i's time, read the answers off its edge arrays."""
    t_i = float(to_seconds(ev["event_time"])[i])
    g = EntityGraph.as_of(ev, t_i)
    keys = g.node_keys
    src, dst = keys[g.edge_src], keys[g.edge_dst]
    if kind in ("device", "ip") or kind in _CODE and kind != "counterparty":
        sel = g.edge_type == _CODE[kind]
    else:
        sel = ~np.isin(g.edge_type, [_CODE["device"], _CODE["ip"]])
    acc, ent = int(ev["account_id"].iloc[i]), int(entity_keys(ev, kind)[i])
    own = sel & (src == acc) & (dst == ent) if ent >= 0 else np.zeros(g.n_edges, dtype=bool)
    stats = None
    if own.any():
        k = int(np.flatnonzero(own)[0])
        stats = (g.n_events[k], g.amount_sum[k], g.first_seen[k], g.last_seen[k])
    accounts = (
        {int(a): float(f) for a, f in zip(src[sel & (dst == ent)], g.first_seen[sel & (dst == ent)], strict=False)}
        if ent >= 0
        else {}
    )
    ents = {int(d): float(f) for d, f in zip(dst[sel & (src == acc)], g.first_seen[sel & (src == acc)], strict=False)}
    return stats, accounts, ents


def _check_row(idx: GraphIndex, ev: pd.DataFrame, i: int, kind: str) -> None:
    stats, accounts, ents = _expected(ev, i, kind)
    es = idx.edge_stats(kind, np.array([i]))
    if stats is None:
        assert es.n_prior[0] == 0 and es.amount_prior[0] == 0.0 and np.isnan(es.first_seen[0]) and np.isnan(es.last_seen[0])
    else:
        assert (es.n_prior[0], es.amount_prior[0], es.first_seen[0], es.last_seen[0]) == pytest.approx(stats)
    na = idx.entity_accounts(kind, np.array([i]))
    assert (
        dict(zip(na.members[na.lo[0] : na.hi[0]].tolist(), na.first_seen[na.lo[0] : na.hi[0]].tolist(), strict=False)) == accounts
    )
    ne = idx.account_entities(kind, np.array([i]))
    assert dict(zip(ne.members[ne.lo[0] : ne.hi[0]].tolist(), ne.first_seen[ne.lo[0] : ne.hi[0]].tolist(), strict=False)) == ents
    assert idx.entity_degree(kind, np.array([i]))[0] == len(accounts)
    assert idx.entity_degree(kind, np.array([i]), exclude_self=True)[0] == len(accounts) - (stats is not None)
    assert idx.account_degree(kind, np.array([i]))[0] == len(ents)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_per_event_queries_equal_entity_graph_as_of_each_event(scenario):
    ev = _coarse(scenario)
    assert ev["event_time"].duplicated().sum() > 100  # the sample really has ties
    idx = GraphIndex(ev)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(ev), size=40, replace=False):
        for kind in KINDS:
            _check_row(idx, ev, int(i), kind)


def test_hand_built_frame_with_same_timestamp_ties():
    ev = _hand()
    idx = GraphIndex(ev)
    es = idx.edge_stats("device")
    assert es.n_prior.tolist() == [0, 0, 1, 2, 0]  # events at the same time never see each other
    assert es.amount_prior.tolist() == [0.0, 0.0, 5.0, 8.0, 0.0]
    assert es.first_seen[2] == es.last_seen[2] == 1.0 and es.first_seen[3] == 1.0 and es.last_seen[3] == 2.0
    assert np.isnan(es.first_seen[[0, 1, 4]]).all()
    deg = idx.entity_degree("device")
    assert deg.tolist() == [0, 1, 1, 2, 0]  # id 2 does not see account 2 (same timestamp as id 1)
    assert idx.entity_degree("device", exclude_self=True).tolist() == [0, 1, 0, 1, 0]
    assert idx.account_degree("device").tolist() == [0, 0, 1, 1, 0]
    assert idx.entity_degree("merchant").tolist() == [0, 0, 0, 0, 0]  # id 4 is the only merchant event
    nb = idx.entity_accounts("device", np.array([3]))
    assert sorted(nb.of(0).tolist()) == [1, 2] and nb.degree.tolist() == [2]
    for i in range(5):
        for kind in ("device", "counterparty", "merchant"):
            _check_row(idx, ev, i, kind)


def test_neighbours_are_ordered_oldest_first_and_expand_keeps_the_most_recent():
    ev = _hand()
    nb = GraphIndex(ev).entity_accounts("device", np.array([3, 0]))
    assert nb.of(0).tolist() == [1, 2]  # first linked at 1.0 and 2.0
    row, pos = nb.expand(max_per_row=1)
    assert row.tolist() == [0] and nb.members[pos].tolist() == [2]
    row, pos = nb.expand()
    assert row.tolist() == [0, 0] and nb.members[pos].tolist() == [1, 2]
    assert nb.ids.tolist() == nb.members.tolist() and (nb.types == _CODE["account"]).all()


def test_second_hop_queries_at_arbitrary_times():
    idx = GraphIndex(_hand())
    dev10 = node_key("device", [10, 99, -3])
    nb = idx.accounts_at("device", dev10, 2.5)
    assert nb.degree.tolist() == [2, 0, 0]  # unknown and negative ids have no neighbours
    assert idx.accounts_at("device", dev10[:1], 2.0).degree.tolist() == [1]  # strictly before t
    assert idx.accounts_at("device", dev10[:1], 1.0).degree.tolist() == [0]
    ne = idx.entities_at("device", [1, 2, 77], 3.0)
    assert ne.degree.tolist() == [1, 1, 0]
    assert idx.snapshot(3.0).n_edges == EntityGraph.as_of(_hand(), 3.0).n_edges


def test_row_order_of_the_frame_does_not_matter():
    ev = _coarse("app_scam_mules")
    shuffled = ev.sample(frac=1.0, random_state=1).reset_index(drop=True)
    a, b = GraphIndex(ev), GraphIndex(shuffled)
    pos = pd.Series(np.arange(len(shuffled)), index=shuffled["event_id"]).loc[ev["event_id"]].to_numpy()
    for kind in ("device", "counterparty"):
        ea, eb = a.edge_stats(kind), b.edge_stats(kind, pos)
        assert np.array_equal(ea.n_prior, eb.n_prior) and np.array_equal(ea.amount_prior, eb.amount_prior)
        assert np.array_equal(a.entity_degree(kind), b.entity_degree(kind, pos))
        assert np.array_equal(a.account_degree(kind), b.account_degree(kind, pos))


def _mutate_from(ev: pd.DataFrame, t0: float) -> pd.DataFrame:
    """Same frame with every event at or after t0 changed (other account, other device, other amount) plus new late events."""
    out = ev.copy()
    late = to_seconds(out["event_time"]) >= t0
    out.loc[late, "account_id"] = out.loc[late, "account_id"] + 1
    out.loc[late, "device_id"] = 7777
    out.loc[late, "amount"] = out.loc[late, "amount"] * 3 + 1
    extra = out.loc[late].head(20).copy()
    extra["event_id"] = np.arange(10**7, 10**7 + len(extra))
    return pd.concat([out, extra], ignore_index=True)


def test_changing_later_events_leaves_the_graph_at_t_unchanged():
    ev = _coarse("app_scam_mules")
    sec = to_seconds(ev["event_time"])
    t0 = float(np.quantile(sec, 0.6))
    mut = _mutate_from(ev, t0)
    a, b = EntityGraph.as_of(ev, t0), EntityGraph.as_of(mut, t0)
    for k, v in a.as_arrays().items():
        assert np.array_equal(v, b.as_arrays()[k]), k
    early = np.flatnonzero(sec < t0)
    ia, ib = GraphIndex(ev), GraphIndex(mut)  # the first len(ev) rows of mut line up with ev
    for kind in ("device", "counterparty", "merchant"):
        ea, eb = ia.edge_stats(kind, early), ib.edge_stats(kind, early)
        np.testing.assert_array_equal(ea.n_prior, eb.n_prior)
        np.testing.assert_array_equal(ea.first_seen, eb.first_seen)
        np.testing.assert_array_equal(ea.last_seen, eb.last_seen)
        # amounts are running-total sums: later events can move them only by float rounding noise
        np.testing.assert_allclose(ea.amount_prior, eb.amount_prior, rtol=1e-9, atol=1e-8)
        np.testing.assert_array_equal(ia.entity_degree(kind, early), ib.entity_degree(kind, early))
        np.testing.assert_array_equal(ia.account_degree(kind, early), ib.account_degree(kind, early))
        na, nb = ia.entity_accounts(kind, early), ib.entity_accounts(kind, early)
        for r in range(0, early.size, 25):
            np.testing.assert_array_equal(na.of(r), nb.of(r))


def test_the_event_itself_and_its_label_are_never_read():
    ev = _hand()
    # a single event: nothing was seen before it
    one = GraphIndex(ev.iloc[:1])
    assert one.edge_stats("device").n_prior.tolist() == [0] and one.entity_degree("device").tolist() == [0]
    # labels and truth columns riding along in the frame change nothing
    labelled = ev.assign(is_fraud=[0, 1, 0, 1, 1], observed_label=[1.0, 0.0, 1.0, 0.0, 1.0], loss_usd=[0.0, 9.0, 0.0, 9.0, 9.0])
    flipped = labelled.assign(is_fraud=1 - labelled["is_fraud"], observed_label=np.nan, loss_usd=0.0)
    a, b = GraphIndex(labelled), GraphIndex(flipped)
    assert np.array_equal(a.entity_degree("device"), b.entity_degree("device"))
    assert np.array_equal(a.edge_stats("device").n_prior, b.edge_stats("device").n_prior)
    assert EntityGraph.as_of(labelled, 9.0).as_arrays().keys() == EntityGraph.as_of(flipped, 9.0).as_arrays().keys()


def test_as_of_is_strictly_before_t():
    ev = _hand()
    assert EntityGraph.as_of(ev, 1.0).n_edges == 0
    assert EntityGraph.as_of(ev, 1.0000001).n_edges == 1
    g2 = EntityGraph.as_of(ev, 2.0)
    assert g2.n_edges == 1 and g2.n_events.tolist() == [1]
    g = EntityGraph.as_of(ev, pd.Timestamp("1970-01-01 00:00:02.5"))
    assert g.as_of_time == 2.5 and g.n_events.sum() == 3
    m = EntityGraph.as_of(ev, 10.0).to_scipy("amount_sum", symmetric=True)
    assert m.shape is not None and m.shape[0] == m.shape[1] and m.nnz == 2 * EntityGraph.as_of(ev, 10.0).n_edges
    with pytest.raises(ValueError, match="weight"):
        g.to_scipy("nope")


def test_validation_errors():
    with pytest.raises(ValueError, match="required"):
        GraphIndex(_hand().drop(columns=["amount"]))
    with pytest.raises(ValueError, match="unknown"):
        GraphIndex(_hand()).edge_stats("nonsense")
    with pytest.raises(ValueError, match="unknown node type"):
        node_key("nonsense", [1])


def test_graph_view_binds_a_row_subset_and_a_cutoff():
    ev = _hand()
    idx = GraphIndex(ev)
    v = GraphView(idx, np.array([3, 1]), cutoff=2.5)
    assert len(v) == 2
    assert v.entity_degree("device").tolist() == [2, 1]
    assert v.account_degree("device").tolist() == [1, 0]
    assert v.edge_stats("device").n_prior.tolist() == [2, 0]
    assert v.entity_accounts("device").degree.tolist() == [2, 1]
    assert v.account_entities("device").degree.tolist() == [1, 0]
    assert v.snapshot().as_of_time == 2.5 and v.snapshot(1.5).as_of_time == 1.5
    with pytest.raises(ValueError, match="no cutoff"):
        GraphView(idx, np.array([0])).snapshot()


def test_to_pyg_raises_import_error_when_torch_geometric_is_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "torch_geometric", None)
    monkeypatch.setitem(sys.modules, "torch_geometric.data", None)
    with pytest.raises(ImportError, match="graph extra"):
        EntityGraph.as_of(_hand(), 9.0).to_pyg()


def test_building_and_querying_200k_events_is_fast(load_factor):
    import time

    rng = np.random.default_rng(0)
    n = 200_000
    ev = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "event_time": np.sort(rng.uniform(0, 30 * 86400, n)),
            "account_id": rng.integers(0, 20_000, n),
            "device_id": np.where(rng.random(n) < 0.9, rng.integers(0, 30_000, n), -1),
            "ip_id": rng.integers(0, 40_000, n),
            "counterparty_id": rng.integers(0, 5_000, n),
            "counterparty_type": pd.Categorical(rng.choice(["merchant", "account", "external", "none"], n)),
            "amount": rng.lognormal(3, 1, n),
        }
    )
    t0 = time.perf_counter()
    idx = GraphIndex(ev)
    for kind in ("device", "ip", "counterparty", "merchant"):
        idx.edge_stats(kind)
        idx.entity_accounts(kind).expand(max_per_row=8)
        idx.account_entities(kind).expand(max_per_row=8)
        idx.entity_degree(kind, exclude_self=True)
    EntityGraph.as_of(ev, 15 * 86400).to_scipy()
    assert time.perf_counter() - t0 < 10 * load_factor()
