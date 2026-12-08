"""Views carry only observable columns; a detector that asks for a leaking or unknown column is refused."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fraudkernel import FEATURE_COLUMNS, LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS
from fraudkernel.detectors import (
    LeakageError,
    build_score_view,
    build_train_view,
    build_views,
    check_requirements,
    get,
)
from fraudkernel.features.schema import to_seconds
from fraudkernel.schema import Requirements


def test_views_hold_event_id_and_feature_columns_only(task):
    tv, sv = build_views(task, get("gradient_boosting").requires, include_raw=True)
    assert list(tv.events.columns) == ["event_id", *FEATURE_COLUMNS]
    assert list(sv.events.columns) == ["event_id", *FEATURE_COLUMNS]
    assert not set(tv.events.columns) & (set(TRUTH_COLUMNS) | set(LABEL_PROCESS_COLUMNS) | {"label_as_of"})
    assert len(tv.events) == len(tv.labels) == len(tv.X) and len(sv.events) == len(sv.X)
    assert set(np.unique(tv.labels)) <= {0, 1} and tv.cutoff == float(task.cutoff)


def test_views_match_the_task_frames_row_for_row(task):
    tv, sv = build_views(task, Requirements(), include_raw=True)
    assert np.array_equal(tv.events["event_id"].to_numpy(), task.train["event_id"].to_numpy())
    assert np.array_equal(sv.events["event_id"].to_numpy(), task.test["event_id"].to_numpy())
    assert np.array_equal(tv.labels, task.train["label_as_of"].to_numpy().astype(int))


def test_no_feature_requirement_means_no_feature_table(task):
    tv, sv = build_views(task, Requirements(features=False))
    assert tv.X is None and sv.X is None


@pytest.mark.parametrize("col", [*TRUTH_COLUMNS, *LABEL_PROCESS_COLUMNS])
def test_requesting_a_truth_or_label_process_column_is_leakage(col):
    with pytest.raises(LeakageError, match=col):
        check_requirements(Requirements(columns=(col,)))


def test_requesting_an_unknown_column_is_refused():
    with pytest.raises(LeakageError, match="not_a_column"):
        check_requirements(Requirements(columns=("not_a_column",)))
    with pytest.raises(LeakageError, match="label_as_of"):  # labels come through TrainView.labels only
        check_requirements(Requirements(columns=("label_as_of",)))


def test_leakage_is_refused_before_any_features_are_built(task):
    class Boom:
        train, test, cutoff = task.train, task.test, task.cutoff

        def features(self, **kw):
            raise AssertionError("features must not be built for a refused detector")

    with pytest.raises(LeakageError, match="is_fraud"):
        build_views(Boom(), Requirements(columns=("is_fraud", "amount")))


def test_observable_columns_may_be_named_and_are_a_no_op():
    check_requirements(Requirements(columns=("amount", "event_id")))


def test_graph_and_sequence_requirements_pass_the_leakage_check():
    assert check_requirements(Requirements(graph=True, sequences=True)) is None


GRAPH_SEQ = Requirements(features=False, graph=True, sequences=True)
KINDS = ("device", "ip", "counterparty")


def test_graph_and_sequence_views_match_the_rows(task):
    tv, sv = build_views(task, GRAPH_SEQ)
    assert tv.graph is not None and tv.sequences is not None and sv.graph is not None and sv.sequences is not None
    assert len(tv.graph) == len(tv.sequences) == len(tv.events)
    assert len(sv.graph) == len(sv.sequences) == len(sv.events)
    assert tv.graph.cutoff == float(task.cutoff)
    assert sv.graph.cutoff is None


def test_tabular_requirements_build_no_graph_or_sequences(task):
    tv, sv = build_views(task, Requirements(features=False))
    assert tv.graph is None and tv.sequences is None and sv.graph is None and sv.sequences is None
    tv, sv = build_views(task, get("gradient_boosting").requires)
    assert tv.graph is None and sv.sequences is None


def test_every_history_and_neighbour_is_strictly_before_its_row(task):
    _, sv = build_views(task, GRAPH_SEQ)
    assert sv.graph is not None and sv.sequences is not None
    t_row = to_seconds(sv.events.event_time)
    t_of = pd.Series(to_seconds(task.stream.event_time), index=task.stream.event_id.to_numpy())
    b = sv.sequences.batch()
    assert b.mask.any()
    hist_t = t_of.reindex(b.event_ids[b.mask]).to_numpy()
    row_t = np.broadcast_to(t_row[:, None], b.mask.shape)[b.mask]
    assert (hist_t < row_t).all() and (b.age[b.mask] > 0).all()
    for kind in KINDS:
        for nb in (sv.graph.entity_accounts(kind), sv.graph.account_entities(kind)):
            row, pos = nb.expand()
            assert (nb.first_seen[pos] < t_row[row]).all()
        es = sv.graph.edge_stats(kind)
        seen = es.n_prior > 0
        assert (es.first_seen[seen] < t_row[seen]).all() and (es.last_seen[seen] < t_row[seen]).all()


def _score_view_results(sv, rows):
    out = {}
    assert sv.graph is not None and sv.sequences is not None
    urows = sv.graph.rows[rows]  # GraphIndex rows are positions in the universe, not in the view
    for kind in KINDS:
        es = sv.graph.index.edge_stats(kind, urows)
        out[f"{kind}.n_prior"] = es.n_prior
        out[f"{kind}.first_seen"] = es.first_seen
        out[f"{kind}.last_seen"] = es.last_seen
        out[f"{kind}.entity_degree"] = sv.graph.index.entity_degree(kind, urows)
        out[f"{kind}.amount_prior"] = es.amount_prior
    b = sv.sequences.batch(rows)
    for name in ("numeric", "categorical", "gaps", "age", "mask", "event_ids"):
        out[f"seq.{name}"] = getattr(b, name)
    return out


def test_later_stream_events_never_change_earlier_scores(task):
    t_test = to_seconds(task.test.event_time)
    t0 = float(np.median(t_test))
    early = np.flatnonzero(t_test < t0)
    assert early.size > 50
    stream = task.stream.copy()
    late = to_seconds(stream.event_time) >= t0
    assert late.sum() > 50
    for col in ("account_id", "device_id", "ip_id", "counterparty_id", "amount", "geo_km", "event_type"):
        stream.loc[late, col] = stream.loc[late, col].to_numpy()[::-1]  # same value set, different assignment
    changed = SimpleNamespace(train=task.train, test=task.test, cutoff=task.cutoff, stream=stream)
    assert not stream.equals(task.stream)
    _, sv_a = build_views(task, GRAPH_SEQ)
    _, sv_b = build_views(changed, GRAPH_SEQ)
    ra, rb = _score_view_results(sv_a, early), _score_view_results(sv_b, early)
    for key, a in ra.items():
        if key.endswith("amount_prior"):
            np.testing.assert_allclose(rb[key], a, rtol=1e-9, atol=1e-6, err_msg=key)  # a running float sum
        else:
            np.testing.assert_array_equal(rb[key], a, err_msg=key)


def test_history_must_hold_every_scored_event(task):
    with pytest.raises(ValueError, match="history lacks"):
        build_score_view(task.test, GRAPH_SEQ, X=None, history=task.stream.iloc[:100])
    with pytest.raises(ValueError, match="history lacks"):
        build_train_view(task.train, GRAPH_SEQ, X=None, cutoff=1.0, history=task.stream.iloc[:100])


def test_tasks_without_a_stream_or_frame_still_build_graph_views(task):
    bare = SimpleNamespace(train=task.train, test=task.test, cutoff=task.cutoff)
    tv, sv = build_views(bare, GRAPH_SEQ)
    assert tv.graph is not None and sv.graph is not None and sv.sequences is not None
    assert len(sv.graph) == len(sv.sequences) == len(task.test)
    assert len(tv.graph) == len(tv.sequences) == len(task.train)
    framed = SimpleNamespace(train=task.train, test=task.test, cutoff=task.cutoff, frame=task.stream)
    _, sv2 = build_views(framed, GRAPH_SEQ)
    assert sv2.graph is not None
    assert len(sv2.graph.index.events) == len(task.stream)


def test_builders_drop_extra_columns_and_leak_nothing(task):
    train = task.train.assign(is_fraud=1, loss_usd=5.0)
    tv = build_train_view(train, Requirements(), X=None, cutoff=1.0)
    sv = build_score_view(task.test.assign(case_id=3), Requirements(), X=None)
    assert "is_fraud" not in tv.events and "case_id" not in sv.events
