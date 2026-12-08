"""tabformer: a hierarchical field-then-row transformer (here called the sequence transformer) with masked-field pretraining.

Written from the method notes of Padhi et al., "Tabular Transformers for Modeling Multivariate Time Series" (ICASSP 2021), never
from the authors' code. The model reads a window of ten rows of one account (the nine most recent earlier events plus the scored
event). Every field of every row is a token: continuous fields are cut into quantile bins, so each field has its own small
vocabulary. A field transformer turns the tokens of one row into a row vector, a sequence transformer turns the ten row vectors
into ten sequence vectors. Pretraining hides 15% of the cells and predicts them back (cross entropy, no labels). The encoder is
then frozen and a small MLP head reads the sequence vector of the scored row (plus the mean over the window) and gives the score.

The contract (`fraudkernel papers check tabformer`): class Detector, registered as "tabformer", fit returns self, one finite
score per row, same input and same seed give identical scores, save then load gives identical scores. Weights go to an .npz
file and the vocabulary to detector.json; nothing executable is written.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, register
from fraudkernel.features.schema import to_seconds
from fraudkernel.schema import Requirements

PAD, MASK, UNK = 0, 1, 2  # token ids shared by every field; real values start at 3
FIRST = 3
NUMERIC_FIELDS = ("amount", "geo_km", "session_sec")
CATEGORICAL_FIELDS = ("event_type", "rail", "counterparty_type", "category")
FIELDS = (*NUMERIC_FIELDS, "gap", "hour", *CATEGORICAL_FIELDS)
CHUNK = 4096  # fixed scoring chunk so results do not depend on the batch size asked for and memory stays small


# -- tokens ----------------------------------------------------------------------------------------------------------------


def quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Interior quantile cut points of the finite values (unique, increasing); empty when there is nothing to cut."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if v.size == 0 or n_bins < 2:
        return np.zeros(0)
    return np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))


def bin_tokens(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Token of each value: FIRST + bin index, or UNK for a missing value."""
    v = np.asarray(values, dtype="float64")
    ok = np.isfinite(v)
    tok = FIRST + np.searchsorted(edges, np.where(ok, v, 0.0), side="right")
    return np.where(ok, tok, UNK).astype(np.int64)


def gap_value(seconds: np.ndarray) -> np.ndarray:
    """The quantised quantity of the time gap: log(1 + seconds)."""
    return np.log1p(np.maximum(np.asarray(seconds, dtype="float64"), 0.0))


def hour_tokens(t: np.ndarray) -> np.ndarray:
    return (FIRST + (np.floor(np.asarray(t, dtype="float64") / 3600.0) % 24)).astype(np.int64)


def mask_cells(tokens: torch.Tensor, rate: float, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace about `rate` of the real cells with MASK. Returns the masked tokens and the boolean mask of hidden cells."""
    draw = torch.rand(tokens.shape, generator=gen)
    hidden = (draw < rate) & (tokens != PAD)
    return torch.where(hidden, torch.full_like(tokens, MASK), tokens), hidden


def balanced_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row order for one head epoch: every legitimate row once, the fraud rows drawn with replacement up to the same count."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if pos.size == 0 or neg.size == 0:
        return rng.permutation(y.size)
    idx = np.concatenate([neg, rng.choice(pos, size=neg.size, replace=True)])
    return rng.permutation(idx)


# -- the network -----------------------------------------------------------------------------------------------------------


class SequenceTransformer(nn.Module):
    """Field transformer (tokens of one row to a row vector), then sequence transformer (rows of a window to window vectors)."""

    def __init__(self, vocab: list[int], d: int, heads: int, field_layers: int, seq_layers: int, window: int, dropout: float):
        super().__init__()
        self.n_fields = len(vocab)
        self.d = d
        self.emb = nn.ModuleList([nn.Embedding(v, d, padding_idx=PAD) for v in vocab])
        self.field_pos = nn.Parameter(torch.randn(self.n_fields, d) * 0.02)
        self.row_pos = nn.Parameter(torch.randn(window, d) * 0.02)

        def stack(n: int) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)

        self.field_enc = stack(field_layers)
        self.seq_enc = stack(seq_layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.ModuleList([nn.Linear(d, v) for v in vocab])

    def encode(self, tok: torch.Tensor) -> torch.Tensor:
        """Sequence vectors (B, T, d) of a token tensor (B, T, F); padded rows are ignored by attention."""
        b, t, f = tok.shape
        x = torch.stack([self.emb[i](tok[:, :, i]) for i in range(f)], dim=2) + self.field_pos
        rows = self.field_enc(x.reshape(b * t, f, self.d)).mean(dim=1).reshape(b, t, self.d)
        pad = tok[:, :, 0] == PAD
        return self.norm(self.seq_enc(rows + self.row_pos[:t], src_key_padding_mask=pad))

    def masked_loss(self, masked: torch.Tensor, target: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor | None:
        """Cross entropy of the hidden cells, summed over fields and averaged over cells; None when nothing is hidden."""
        n = int(hidden.sum())
        if n == 0:
            return None
        se = self.encode(masked)
        loss = se.new_zeros(())
        for i, head in enumerate(self.out):
            sel = hidden[:, :, i]
            if sel.any():
                loss = loss + nn.functional.cross_entropy(head(se[sel]), target[:, :, i][sel], reduction="sum")
        return loss / n


class _Head(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


def _pool(se: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    """Head input: the scored row's vector (last position) joined with the mean over the real rows of the window."""
    real = (tok[:, :, 0] != PAD).unsqueeze(-1).to(se.dtype)
    mean = (se * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
    return torch.cat([se[:, -1], mean], dim=-1)


@contextlib.contextmanager
def _torch_scope(seed: int | None, threads: int = 2):
    """Fixed thread count and (when a seed is given) a forked random state, restored afterwards."""
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        if seed is None:
            yield
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                yield
    finally:
        torch.set_num_threads(old)


# -- the detector ----------------------------------------------------------------------------------------------------------


@register("tabformer")
class Detector(BaseDetector):
    """Sequence transformer over windows of ten rows of one account, pretrained by masked fields, frozen, MLP head."""

    name = "tabformer"
    paradigm = "sequence"
    requires = Requirements(features=False, labels=True, sequences=True)
    version = "1"

    def __init__(
        self,
        window: int = 10,
        d_model: int = 32,
        n_heads: int = 2,
        field_layers: int = 1,
        seq_layers: int = 1,
        dropout: float = 0.0,
        n_bins: int = 8,
        max_categories: int = 48,
        mask_rate: float = 0.15,
        pretrain_windows: int = 4000,
        pretrain_epochs: int = 2,
        pretrain_batch: int = 128,
        pretrain_lr: float = 2e-3,
        head_rows: int = 6000,
        head_hidden: int = 32,
        head_epochs: int = 6,
        head_batch: int = 256,
        head_lr: float = 3e-3,
        seed: int = 0,
    ) -> None:
        if window < 2:
            raise ValueError("window must be at least 2 (one earlier event and the scored event)")
        if d_model % n_heads:
            raise ValueError("d_model must be a multiple of n_heads")
        self._p = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self._reset()

    def _reset(self) -> None:
        self._edges: dict[str, list[float]] = {}
        self._cats: dict[str, list[str]] = {}
        self._vocab: list[int] = []
        self._net: SequenceTransformer | None = None
        self._head: _Head | None = None
        self._buf_acct = np.zeros(0, dtype="int64")
        self._buf_time = np.zeros(0)
        self._buf_tok = np.zeros((0, self._p["window"] - 1, len(FIELDS)), dtype="int16")
        self._info: dict[str, Any] = {}

    def get_params(self) -> dict[str, Any]:
        return dict(self._p)

    # -- tokenising --------------------------------------------------------------------------------------------------------

    def _vocab_sizes(self) -> list[int]:
        out = []
        for f in FIELDS:
            if f == "hour":
                out.append(FIRST + 24)
            elif f in CATEGORICAL_FIELDS:
                out.append(FIRST + len(self._cats[f]))
            else:
                out.append(FIRST + len(self._edges[f]) + 1)
        return out

    def _cat_tokens(self, field: str, values: pd.Series) -> np.ndarray:
        lut = {v: FIRST + i for i, v in enumerate(self._cats[field])}
        return values.astype(str).map(lut).fillna(UNK).to_numpy(dtype="int64")

    def _current(self, events: pd.DataFrame, t_cur: np.ndarray) -> np.ndarray:
        """Tokens (B, F) of the scored rows themselves; the gap column is filled by the caller."""
        cur = np.full((len(events), len(FIELDS)), UNK, dtype="int64")
        for i, f in enumerate(FIELDS):
            if f in NUMERIC_FIELDS:
                v = events[f].to_numpy(dtype="float32", na_value=np.nan).astype("float64")
                cur[:, i] = bin_tokens(v, np.asarray(self._edges[f]))
            elif f == "hour":
                cur[:, i] = hour_tokens(t_cur)
            elif f in CATEGORICAL_FIELDS:
                cur[:, i] = self._cat_tokens(f, events[f])
        return cur

    def _gap_token(self, seconds: np.ndarray, ok: np.ndarray) -> np.ndarray:
        return np.where(ok, bin_tokens(gap_value(seconds), np.asarray(self._edges["gap"])), UNK)

    def _history_from_view(self, sequences: Any, positions: np.ndarray, t_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """History tokens (B, T-1, F) and the gap-to-previous seconds of the scored rows, from a SequenceView."""
        n = self._p["window"] - 1
        sb = sequences.batch(positions, n=n)
        b = len(positions)
        hist = np.zeros((b, n, len(FIELDS)), dtype="int64")
        mask = sb.mask
        t_hist = t_cur[:, None] - sb.age
        gap_tok = self._gap_token(sb.gaps, mask)
        first_real = mask & ~np.concatenate([np.zeros((b, 1), dtype=bool), mask[:, :-1]], axis=1)
        gap_tok = np.where(first_real, UNK, gap_tok)  # the oldest event of a window has no earlier neighbour in it
        for i, f in enumerate(FIELDS):
            if f in NUMERIC_FIELDS:
                col = sb.numeric[:, :, sb.numeric_names.index(f)].astype("float64")
                col = np.where(mask, np.where(np.isfinite(col), col, np.nan), np.nan)
                tok = bin_tokens(col, np.asarray(self._edges[f]))
            elif f == "gap":
                tok = gap_tok
            elif f == "hour":
                tok = hour_tokens(t_hist)
            else:
                codes = sb.categorical[:, :, sb.categorical_names.index(f)]
                values = sequences.categories[f]
                lut = {v: FIRST + i for i, v in enumerate(self._cats[f])}
                table = np.array([UNK] + [lut.get(str(v), UNK) for v in values], dtype="int64")
                tok = table[np.where(mask, codes, 0)]
            hist[:, :, i] = np.where(mask, tok, PAD)
        last_gap = np.where(mask[:, -1], sb.age[:, -1], np.nan)
        return hist, last_gap

    def _history_from_buffer(self, accounts: np.ndarray, t_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """History of each account as it stood at the end of training (used when a view carries no sequences)."""
        n = self._p["window"] - 1
        hist = np.zeros((len(accounts), n, len(FIELDS)), dtype="int64")
        gap = np.full(len(accounts), np.nan)
        if self._buf_acct.size:
            k = np.minimum(np.searchsorted(self._buf_acct, accounts), self._buf_acct.size - 1)
            found = self._buf_acct[k] == accounts
            hist[found] = self._buf_tok[k[found]]
            gap[found] = t_cur[found] - self._buf_time[k[found]]
        return hist, gap

    def _windows(self, events: pd.DataFrame, sequences: Any, positions: np.ndarray) -> np.ndarray:
        """Token windows (B, T, F) for the rows at `positions`: earlier history oldest first, the scored row last."""
        sub = events.iloc[positions]
        t_cur = to_seconds(sub["event_time"])
        cur = self._current(sub, t_cur)
        if sequences is not None:
            hist, last_gap = self._history_from_view(sequences, positions, t_cur)
        else:
            hist, last_gap = self._history_from_buffer(sub["account_id"].to_numpy(dtype="int64"), t_cur)
        cur[:, FIELDS.index("gap")] = self._gap_token(np.nan_to_num(last_gap), np.isfinite(last_gap))
        return np.concatenate([hist, cur[:, None, :]], axis=1)

    def _all_windows(self, events: pd.DataFrame, sequences: Any, positions: np.ndarray) -> np.ndarray:
        parts = [self._windows(events, sequences, positions[i : i + CHUNK]) for i in range(0, len(positions), CHUNK)]
        w = self._p["window"]
        return np.concatenate(parts).astype("int16") if parts else np.zeros((0, w, len(FIELDS)), dtype="int16")

    # -- fitting -----------------------------------------------------------------------------------------------------------

    def _build_vocab(self, train: TrainView, rng: np.random.Generator) -> None:
        ev = train.events
        nb = self._p["n_bins"]
        for f in NUMERIC_FIELDS:
            v = ev[f].to_numpy(dtype="float32", na_value=np.nan).astype("float64")
            self._edges[f] = quantile_edges(v, nb).tolist()
        for f in CATEGORICAL_FIELDS:
            counts = ev[f].astype(str).value_counts()
            top = counts.sort_values(ascending=False, kind="stable").head(self._p["max_categories"]).index.tolist()
            self._cats[f] = sorted(top)
        # gap edges: seconds from the previous event of the account, read off a sample of training rows
        self._edges["gap"] = []
        sample = np.sort(rng.choice(len(ev), size=min(len(ev), 20000), replace=False)) if len(ev) else np.zeros(0, dtype="int64")
        if sample.size and train.sequences is not None:
            sb = train.sequences.batch(sample, n=1)
            self._edges["gap"] = quantile_edges(gap_value(sb.age[sb.mask[:, 0], 0]), nb).tolist()
        self._vocab = self._vocab_sizes()

    def _make_models(self) -> None:
        p = self._p
        self._net = SequenceTransformer(
            self._vocab, p["d_model"], p["n_heads"], p["field_layers"], p["seq_layers"], p["window"], p["dropout"]
        )
        self._head = _Head(p["d_model"], p["head_hidden"])

    def _embed(self, tok: np.ndarray) -> torch.Tensor:
        assert self._net is not None
        outs = []
        with torch.no_grad():
            for i in range(0, len(tok), CHUNK):
                t = torch.from_numpy(tok[i : i + CHUNK].astype("int64"))
                outs.append(_pool(self._net.encode(t), t))
        return torch.cat(outs) if outs else torch.zeros((0, 2 * self._p["d_model"]))

    def fit(self, train: TrainView) -> BaseDetector:
        if train.sequences is None:
            raise ValueError("this detector needs the sequence view (Requirements(sequences=True))")
        p = self._p
        self._reset()
        rng = np.random.default_rng(p["seed"])
        ev = train.events
        y = np.asarray(train.labels).astype(int)
        n = len(ev)
        self._build_vocab(train, rng)
        with _torch_scope(p["seed"]):
            self._make_models()
            assert self._net is not None and self._head is not None
            # 1. masked-field pretraining on windows anchored at a sample of training rows (labels are never read here)
            pre_pos = np.sort(rng.choice(n, size=min(n, p["pretrain_windows"]), replace=False)) if n else np.zeros(0, "int64")
            pre = self._all_windows(ev, train.sequences, pre_pos)
            gen = torch.Generator().manual_seed(p["seed"])
            opt = torch.optim.AdamW(self._net.parameters(), lr=p["pretrain_lr"], weight_decay=0.01)
            self._net.train()
            losses: list[float] = []
            for _ in range(p["pretrain_epochs"]):
                order = rng.permutation(len(pre))
                for i in range(0, len(order), p["pretrain_batch"]):
                    target = torch.from_numpy(pre[order[i : i + p["pretrain_batch"]]].astype("int64"))
                    masked, hidden = mask_cells(target, p["mask_rate"], gen)
                    loss = self._net.masked_loss(masked, target, hidden)
                    if loss is None:
                        continue
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
            self._net.eval()
            for prm in self._net.parameters():
                prm.requires_grad_(False)
            # 2. frozen encoder and an MLP head on the last-row label; fraud rows are upsampled to match the others
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            cap = p["head_rows"]
            pos = np.sort(rng.choice(pos, size=min(pos.size, cap // 2), replace=False)) if pos.size else pos
            neg = np.sort(rng.choice(neg, size=min(neg.size, cap - pos.size), replace=False)) if neg.size else neg
            head_pos = np.concatenate([pos, neg]).astype("int64")
            yh = np.concatenate([np.ones(pos.size, int), np.zeros(neg.size, int)])
            head_losses: list[float] = []
            if pos.size and neg.size:
                z = self._embed(self._all_windows(ev, train.sequences, head_pos))
                hopt = torch.optim.Adam(self._head.parameters(), lr=p["head_lr"])
                self._head.train()
                for _ in range(p["head_epochs"]):
                    order = balanced_indices(yh, rng)
                    for i in range(0, len(order), p["head_batch"]):
                        b = order[i : i + p["head_batch"]]
                        out = self._head(z[b])
                        loss = nn.functional.binary_cross_entropy_with_logits(out, torch.from_numpy(yh[b]).float())
                        hopt.zero_grad()
                        loss.backward()
                        hopt.step()
                        head_losses.append(float(loss.detach()))
            else:  # a single class gives nothing to separate: the head outputs a constant 0
                with torch.no_grad():
                    last = self._head.net[-1]
                    assert isinstance(last, nn.Linear)
                    last.weight.zero_()
                    last.bias.zero_()
            self._head.eval()
            self._info = {
                "n_train_rows": int(n),
                "n_pretrain_windows": int(len(pre)),
                "n_head_rows": int(len(head_pos)),
                "n_head_fraud": int(pos.size),
                "pretrain_loss_first": losses[0] if losses else None,
                "pretrain_loss_last": losses[-1] if losses else None,
                "head_loss_last": head_losses[-1] if head_losses else None,
            }
        self._build_buffer(train)
        return self

    def _build_buffer(self, train: TrainView) -> None:
        """Per account, the last (window - 1) training rows as tokens: the history a lone-row call (no sequence view) reads."""
        ev = train.events
        if len(ev) == 0 or train.sequences is None:
            return
        acct = ev["account_id"].to_numpy(dtype="int64")
        t = to_seconds(ev["event_time"])
        order = np.lexsort((np.arange(len(ev)), t, acct))
        sa = acct[order]
        is_last = np.ones(len(order), dtype=bool)
        is_last[:-1] = sa[1:] != sa[:-1]
        last = order[is_last & (sa >= 0)]
        if last.size == 0:
            return
        win = self._all_windows(ev, train.sequences, last)
        self._buf_acct = acct[last]
        self._buf_time = t[last]
        self._buf_tok = win[:, 1:, :].astype("int16")
        srt = np.argsort(self._buf_acct, kind="stable")
        self._buf_acct, self._buf_time, self._buf_tok = self._buf_acct[srt], self._buf_time[srt], self._buf_tok[srt]

    # -- scoring -----------------------------------------------------------------------------------------------------------

    def score(self, batch: ScoreView) -> np.ndarray:
        if self._net is None or self._head is None:
            raise RuntimeError("fit or load the detector first")
        n = len(batch.events)
        out = np.zeros(n, dtype="float64")
        with _torch_scope(None):
            for i in range(0, n, CHUNK):
                pos = np.arange(i, min(n, i + CHUNK), dtype="int64")
                tok = self._windows(batch.events, batch.sequences, pos)
                t = torch.from_numpy(tok.astype("int64"))
                with torch.no_grad():
                    out[pos] = self._head(_pool(self._net.encode(t), t)).double().numpy()
        return out

    # -- persistence -------------------------------------------------------------------------------------------------------

    def _get_state(self) -> dict[str, Any]:
        return {"edges": self._edges, "cats": self._cats, "vocab": self._vocab, "info": self._info}

    def _set_state(self, state: dict[str, Any]) -> None:
        self._edges = {k: [float(x) for x in v] for k, v in state["edges"].items()}
        self._cats = {k: [str(x) for x in v] for k, v in state["cats"].items()}
        self._vocab = [int(v) for v in state["vocab"]]
        self._info = dict(state.get("info", {}))

    def _save_files(self, directory: Path) -> None:
        if self._net is None or self._head is None:
            raise RuntimeError("nothing to save: the detector is not fitted")
        arrays = {"net." + k: v.detach().cpu().numpy() for k, v in self._net.state_dict().items()}
        arrays.update({"head." + k: v.detach().cpu().numpy() for k, v in self._head.state_dict().items()})
        arrays.update(buf_acct=self._buf_acct, buf_time=self._buf_time, buf_tok=self._buf_tok)
        np.savez(directory / "weights.npz", **arrays)

    def _load_files(self, directory: Path) -> None:
        with _torch_scope(0):
            self._make_models()
        assert self._net is not None and self._head is not None
        with np.load(directory / "weights.npz") as z:
            self._net.load_state_dict({k[4:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("net.")})
            self._head.load_state_dict({k[5:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("head.")})
            self._buf_acct, self._buf_time, self._buf_tok = z["buf_acct"], z["buf_time"], z["buf_tok"]
        self._net.eval()
        self._head.eval()
