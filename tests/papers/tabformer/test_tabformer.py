"""tabformer paper folder: tokens, masking, windows (order, padding, no future leak), determinism, persistence, a signal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from fraudkernel.bench.papers_check import _import_detector  # noqa: E402
from fraudkernel.detectors import ScoreView, TrainView  # noqa: E402
from fraudkernel.detectors.registry import unregister  # noqa: E402
from fraudkernel.seq import SequenceView  # noqa: E402

FOLDER = Path(__file__).resolve().parents[3] / "research" / "papers" / "tabformer"
FAST = dict(
    d_model=16,
    pretrain_windows=600,
    pretrain_epochs=2,
    pretrain_batch=64,
    head_rows=2000,
    head_epochs=40,
    head_batch=128,
    head_lr=1e-2,
)


@pytest.fixture(scope="module")
def mod():
    unregister("tabformer")
    m = _import_detector(FOLDER, "tabformer")
    yield m
    unregister("tabformer")


def _events(n_acct: int = 60, per: int = 40, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """A stream of per-account histories. Fraud rows carry an amount about fifty times the usual one (the planted signal)."""
    rng = np.random.default_rng(seed)
    n = n_acct * per
    acct = np.repeat(np.arange(n_acct), per)
    t = np.concatenate([np.cumsum(rng.uniform(600, 7200, per)) + a for a in range(n_acct)])
    y = (rng.random(n) < 0.12).astype(int)
    amount = rng.lognormal(3.0, 0.4, n) * np.where(y == 1, 50.0, 1.0)
    ev = pd.DataFrame(
        {
            "event_time": t,
            "account_id": acct,
            "amount": amount,
            "geo_km": rng.exponential(5.0, n),
            "session_sec": rng.exponential(120.0, n),
            "event_type": rng.choice(["pay", "login"], n),
            "rail": rng.choice(["card", "ach"], n),
            "counterparty_type": rng.choice(["merchant", "account"], n),
            "category": rng.choice(["a", "b", "c"], n),
        }
    )
    order = np.argsort(ev["event_time"].to_numpy(), kind="stable")
    ev = ev.iloc[order].reset_index(drop=True)
    ev.insert(0, "event_id", np.arange(n))
    return ev, y[order]


def _train_view(ev: pd.DataFrame, y: np.ndarray) -> TrainView:
    return TrainView(events=ev, labels=y, X=None, cutoff=float(ev["event_time"].max()), sequences=SequenceView(ev, n=9))


def _score_view(ev: pd.DataFrame) -> ScoreView:
    return ScoreView(events=ev, X=None, sequences=SequenceView(ev, n=9))


@pytest.fixture(scope="module")
def fitted(mod):
    ev, y = _events()
    det = mod.Detector(**FAST).fit(_train_view(ev, y))
    return det, ev, y


# -- tokens ----------------------------------------------------------------------------------------------------------------


def test_special_tokens_and_fields(mod):
    assert (mod.PAD, mod.MASK, mod.UNK, mod.FIRST) == (0, 1, 2, 3)
    assert len(mod.FIELDS) == 9 and "gap" in mod.FIELDS and "hour" in mod.FIELDS


def test_quantile_bins_are_monotone_and_missing_is_unknown(mod):
    v = np.arange(100, dtype="float64")
    edges = mod.quantile_edges(v, 4)
    assert len(edges) == 3 and (np.diff(edges) > 0).all()
    tok = mod.bin_tokens(np.array([-5.0, 10.0, 60.0, 1e9, np.nan]), edges)
    assert tok[0] == mod.FIRST and tok[3] == mod.FIRST + 3 and tok[4] == mod.UNK
    assert tok[0] <= tok[1] <= tok[2] <= tok[3]
    assert mod.quantile_edges(np.array([np.nan]), 4).size == 0  # nothing to cut
    assert (mod.bin_tokens(v, np.zeros(0)) == mod.FIRST).all()  # one bin for a field with no edges


def test_hour_and_gap_tokens(mod):
    h = mod.hour_tokens(np.array([0.0, 3599.0, 3600.0, 86400.0 + 7200.0]))
    assert h.tolist() == [mod.FIRST, mod.FIRST, mod.FIRST + 1, mod.FIRST + 2]
    g = mod.gap_value(np.array([0.0, 9.0, -3.0]))
    assert g[0] == 0.0 and g[2] == 0.0 and g[1] == pytest.approx(np.log(10.0))


def test_masking_rate_and_pad_is_never_masked(mod):
    tok = torch.randint(mod.FIRST, 20, (400, 10, 9))
    tok[:, :3, :] = mod.PAD
    gen = torch.Generator().manual_seed(1)
    masked, hidden = mod.mask_cells(tok, 0.15, gen)
    real = tok != mod.PAD
    assert not hidden[~real].any() and (masked[~real] == mod.PAD).all()
    assert (masked[hidden] == mod.MASK).all() and torch.equal(masked[~hidden], tok[~hidden])
    assert hidden[real].float().mean().item() == pytest.approx(0.15, abs=0.015)


def test_balanced_indices_match_the_classes(mod):
    y = np.array([0] * 90 + [1] * 10)
    idx = mod.balanced_indices(y, np.random.default_rng(0))
    assert len(idx) == 180 and (y[idx] == 1).sum() == 90 and (y[idx] == 0).sum() == 90
    one = mod.balanced_indices(np.zeros(5, dtype=int), np.random.default_rng(0))
    assert sorted(one.tolist()) == [0, 1, 2, 3, 4]


# -- windows ---------------------------------------------------------------------------------------------------------------


def test_window_order_scored_row_last_and_padding(mod, fitted):
    det, ev, _ = fitted
    pos = np.arange(len(ev), dtype="int64")
    w = det._all_windows(ev, SequenceView(ev, n=9), pos)
    assert w.shape == (len(ev), 10, len(mod.FIELDS))
    first_of_acct = np.flatnonzero(~ev["account_id"].duplicated().to_numpy())
    assert (w[first_of_acct, :9, :] == 0).all()  # no history: nine padded rows
    third = np.flatnonzero((ev.groupby("account_id").cumcount() == 2).to_numpy())[0]
    assert (w[third, :7, :] == 0).all() and (w[third, 7:, 0] != 0).all()  # two earlier events, left padded
    # the row before the scored one in the window is the previous event of the same account, so its tokens equal that row's own
    acct = ev["account_id"].to_numpy()
    prev = np.flatnonzero(acct == acct[third])[1]
    own = det._all_windows(ev, SequenceView(ev, n=9), np.array([prev], dtype="int64"))
    fields = list(mod.FIELDS)
    for f in ("amount", "geo_km", "session_sec", "event_type", "rail", "counterparty_type", "category", "hour"):
        assert w[third, 8, fields.index(f)] == own[0, 9, fields.index(f)]


def test_windows_follow_the_order_of_positions_when_lengths_match(fitted):
    """Regression: with len(positions) == len(events) the rows were taken in stream order, not in the order asked for, so a
    permuted position list paired each window with another event's current row (and, in training, with another event's label)."""
    det, ev, _ = fitted
    seq = SequenceView(ev, n=9)
    ident = np.arange(len(ev), dtype="int64")
    perm = np.random.default_rng(3).permutation(len(ev)).astype("int64")
    base = det._windows(ev, seq, ident)
    got = det._windows(ev, seq, perm)
    assert np.array_equal(got, base[perm])
    # the chunked entry point the head and the scorer use agrees on a permutation of the whole stream
    assert np.array_equal(det._all_windows(ev, seq, perm), det._all_windows(ev, seq, ident)[perm])
    # a strict subset in a shuffled order already worked; it must keep working
    sub = perm[: len(ev) // 2]
    assert np.array_equal(det._windows(ev, seq, sub), base[sub])


def test_no_future_leak_into_a_window(fitted):
    det, ev, _ = fitted
    pos = np.arange(len(ev), dtype="int64")
    base = det._all_windows(ev, SequenceView(ev, n=9), pos)
    cut = len(ev) // 2
    changed = ev.copy()
    changed.loc[cut:, "amount"] = 1e9  # everything from the cut on changes
    changed.loc[cut:, "category"] = "zzz"
    other = det._all_windows(changed, SequenceView(changed, n=9), pos)
    t = ev["event_time"].to_numpy()
    before = t < t[cut]  # rows strictly before the cut time see no changed event
    assert before.any() and np.array_equal(base[before], other[before])
    assert not np.array_equal(base[cut:], other[cut:])


def test_padded_rows_are_ignored_by_attention(fitted):
    det, _, _ = fitted
    net = det._net
    g = torch.Generator().manual_seed(3)
    tok = torch.randint(3, 5, (4, 10, 9), generator=g)
    tok[:, :6, :] = 0
    a = net.encode(tok)
    tok2 = tok.clone()
    tok2[:, :6, 1:] = torch.randint(3, 5, (4, 6, 8), generator=g)  # the pad test reads field 0 only
    b = net.encode(tok2)
    assert torch.allclose(a[:, 6:], b[:, 6:], atol=1e-5)


# -- fit, score, persistence -----------------------------------------------------------------------------------------------


def test_planted_signal_is_learned(fitted):
    det, ev, y = fitted
    s = det.score(_score_view(ev))
    assert s.shape == (len(ev),) and np.isfinite(s).all()
    assert s[y == 1].mean() > s[y == 0].mean()
    ranks = pd.Series(s).rank().to_numpy()
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    assert auc > 0.75


def test_same_seed_same_scores_and_save_load_equal(mod, fitted, tmp_path):
    det, ev, y = fitted
    again = mod.Detector(**FAST).fit(_train_view(ev, y))
    view = _score_view(ev)
    s = det.score(view)
    assert np.array_equal(s, again.score(view))
    out = det.save(tmp_path / "m")
    assert sorted(p.name for p in out.iterdir()) == ["detector.json", "weights.npz"]
    meta = json.loads((out / "detector.json").read_text())
    assert meta["name"] == "tabformer" and meta["params"]["d_model"] == 16
    back = mod.Detector.load(out)
    assert np.array_equal(s, back.score(view))
    assert np.array_equal(det.score(ScoreView(ev, None)), back.score(ScoreView(ev, None)))  # the buffer path survives too


def test_different_seed_changes_the_model(mod, fitted):
    det, ev, y = fitted
    other = mod.Detector(**FAST, seed=7).fit(_train_view(ev, y))
    view = _score_view(ev)
    assert not np.array_equal(det.score(view), other.score(view))


def test_single_class_fit_is_finite_and_constant(mod):
    ev, y = _events(n_acct=10, per=15)
    det = mod.Detector(**FAST).fit(_train_view(ev, np.zeros_like(y)))
    s = det.score(_score_view(ev))
    assert np.isfinite(s).all() and (s == 0.0).all()
    det2 = mod.Detector(**FAST).fit(_train_view(ev, np.ones_like(y)))
    assert np.isfinite(det2.score(_score_view(ev))).all()


def test_no_sequence_buffer_path_is_finite_and_uses_training_history(fitted):
    det, ev, _ = fitted
    s = det.score(ScoreView(ev.iloc[:50], None))
    assert s.shape == (50,) and np.isfinite(s).all()
    hist, gap = det._history_from_buffer(np.array([0, 10**9]), np.array([1e7, 1e7]))
    assert (hist[0, :, 0] != 0).all() and np.isfinite(gap[0])  # account 0 was seen in training
    assert (hist[1] == 0).all() and np.isnan(gap[1])  # an unknown account has no history


def test_unknown_category_maps_to_the_unknown_token(mod, fitted):
    det, ev, _ = fitted
    odd = ev.iloc[:20].copy()
    odd["category"] = "never-seen"
    w = det._all_windows(odd, SequenceView(odd, n=9), np.arange(20, dtype="int64"))
    assert (w[:, 9, list(mod.FIELDS).index("category")] == mod.UNK).all()


def test_constructor_and_fit_guards(mod):
    with pytest.raises(ValueError, match="window"):
        mod.Detector(window=1)
    with pytest.raises(ValueError, match="multiple"):
        mod.Detector(d_model=10, n_heads=4)
    ev, y = _events(n_acct=5, per=10)
    with pytest.raises(ValueError, match="sequence"):
        mod.Detector(**FAST).fit(TrainView(events=ev, labels=y, X=None, cutoff=1.0))
    with pytest.raises(RuntimeError, match="fit or load"):
        mod.Detector(**FAST).score(ScoreView(ev, None))
