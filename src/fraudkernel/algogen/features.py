"""Recipe R2: a feature proposer and a point-in-time leakage guard.

The Algogen™ pattern again: a generative model proposes features as *typed specs*, and deterministic
code decides. Code compiles each spec with a point-in-time aggregator (only strictly earlier events,
never a label), proves that by rewriting the future and the labels and checking nothing moved, and
keeps a feature only if its lift on a held-out future window has a confidence interval above zero.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from fraudkernel.eval.splits import honest_split
from fraudkernel.features.pit import _codes, _distinct_other, build_features
from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema, to_seconds

from .llm import LLMClient, extract_json
from .rules import FORBIDDEN_FIELDS, RuleError

WINDOWS: dict[str, float] = {
    "1h": 3600.0,
    "6h": 6 * 3600.0,
    "24h": 86400.0,
    "7d": 7 * 86400.0,
    "30d": 30 * 86400.0,
    "all": np.inf,
}
AGGS = ("count", "sum", "mean", "ratio", "distinct", "since_prev")
NUMERIC_OVER = ("amount", "geo_km", "session_sec")
LABEL_COLUMNS = ("is_fraud", "observed_label", "label_time", "label_source", "case_id", "typology", "friendly_fraud",
                 "loss_usd", "reviewed", "review_time", "legacy_score")  # fmt: skip


@dataclass(frozen=True)
class FeatureSpec:
    """A point-in-time aggregate of one entity's earlier events.

    * ``count``: events by ``entity`` in the window.
    * ``sum`` / ``mean``: of ``over`` (amount, geo_km or session_sec) in the window.
    * ``ratio``: this event's amount divided by the entity's mean amount in the window.
    * ``distinct``: distinct values of the entity column ``over`` seen with this entity so far (window ``all``).
    * ``since_prev``: seconds since the entity's previous event (window ``all``).
    """

    name: str
    entity: str
    agg: str
    window: str = "all"
    over: str | None = None

    def key(self) -> tuple[str, str, str, str | None]:
        """The identity of the spec, ignoring its display name."""
        return (self.entity, self.agg, self.window, self.over)


def parse_spec(obj: Any, entities: Sequence[str], numeric: Sequence[str] = NUMERIC_OVER) -> FeatureSpec:
    """Validate one JSON-like proposal into a :class:`FeatureSpec` or raise :class:`RuleError`."""
    if not isinstance(obj, dict):
        raise RuleError("grammar", "a feature spec must be a JSON object")
    extra = set(obj) - {"name", "entity", "agg", "window", "over"}
    if extra:
        raise RuleError("grammar", f"unknown keys {sorted(extra)}")
    entity, agg = obj.get("entity"), obj.get("agg")
    window, over = obj.get("window", "all"), obj.get("over")
    for label, v in (("entity", entity), ("over", over)):
        if isinstance(v, str) and (v in FORBIDDEN_FIELDS or v in LABEL_COLUMNS):
            raise RuleError("forbidden", f"{label} {v!r} is a label or ground-truth column")
    if not isinstance(entity, str) or entity not in entities:
        raise RuleError("grammar", f"entity must be one of {list(entities)}")
    if agg not in AGGS:
        raise RuleError("grammar", f"agg must be one of {list(AGGS)}")
    if window not in WINDOWS:
        raise RuleError("grammar", f"window must be one of {list(WINDOWS)} (no future windows)")
    if agg in ("distinct", "since_prev") and window != "all":
        raise RuleError("grammar", f"{agg} only supports window 'all'")
    if agg in ("sum", "mean") and over not in numeric:
        raise RuleError("grammar", f"{agg} needs over in {list(numeric)}")
    if agg == "distinct" and (over not in entities or over == entity):
        raise RuleError("grammar", "distinct needs over = a different entity column")
    if agg in ("count", "ratio", "since_prev") and over is not None:
        raise RuleError("grammar", f"{agg} takes no 'over'")
    name = str(obj.get("name") or f"{entity}_{agg}_{window}_{over or ''}").replace(" ", "_")[:60]
    return FeatureSpec(name, entity, agg, window, over)


def compile_feature(spec: FeatureSpec, df: pd.DataFrame, schema: Schema = DEFAULT_SCHEMA) -> np.ndarray:
    """Evaluate ``spec`` for every row using only strictly earlier events of the same entity."""
    t = to_seconds(df[schema.time])
    t0 = float(t.min())
    w = WINDOWS[spec.window]
    span = float(t.max() - t0 + (0.0 if np.isinf(w) else w) + 1.0)
    raw = _codes(df[spec.entity])
    valid = raw >= 0
    code = np.where(valid, raw, 0).astype("int64")
    if spec.agg == "distinct":
        o = _codes(df[spec.over])  # type: ignore[index]
        v = _distinct_other(raw, o, t, t0, span)
        return np.where(valid, v, np.nan)
    key = code.astype("float64") * span + (t - t0)
    order = np.argsort(key, kind="stable")
    ks, ts = key[order], t[order]
    start = np.searchsorted(ks, code.astype("float64") * span, side="left")
    hi = np.searchsorted(ks, key, side="left")
    lo = start if np.isinf(w) else np.maximum(np.searchsorted(ks, key - w, side="left"), start)
    n = (hi - lo).astype("float64")
    if spec.agg == "count":
        out = n
    elif spec.agg == "since_prev":
        out = np.where(hi > start, t - ts[np.maximum(hi - 1, 0)], np.nan)
    else:
        col = "amount" if spec.agg == "ratio" else spec.over
        vals = df[col if col != "amount" else schema.amount].to_numpy("float64")[order]
        csum = np.concatenate([[0.0], np.cumsum(vals)])
        mean = np.where(n > 0, (csum[hi] - csum[lo]) / np.maximum(n, 1), np.nan)
        if spec.agg == "sum":
            out = csum[hi] - csum[lo]
        elif spec.agg == "mean":
            out = mean
        else:
            amt = df[schema.amount].to_numpy("float64")
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.where(mean > 0, amt / mean, np.nan)
    return np.where(valid, out, np.nan)


@dataclass
class PitCheck:
    """Result of the leakage proof for one feature."""

    ok: bool
    reason: str = ""


CompileFn = Callable[[FeatureSpec, pd.DataFrame], np.ndarray]


def _scramble_future(df: pd.DataFrame, t_star: float, schema: Schema, rng: np.random.Generator) -> pd.DataFrame:
    """Rewrite every event at or after ``t_star``: new amounts, shuffled ids, and wiped labels."""
    out = df.copy()
    fut = to_seconds(out[schema.time]) >= t_star
    n = int(fut.sum())
    for c in out.columns:
        if c == schema.time:
            continue
        s = out[c]
        if c.endswith("_id") and c != schema.event_id:
            vals = s.to_numpy().copy()
            vals[fut] = rng.permutation(vals[fut])
            out[c] = vals
        elif c in (schema.amount, "geo_km", "session_sec"):
            vals = s.to_numpy("float64").copy()
            vals[fut] = rng.uniform(0.0, 1e5, n)
            out[c] = vals
    return out


def _scramble_labels(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for c in LABEL_COLUMNS:
        if c in out.columns:
            out[c] = rng.permutation(out[c].to_numpy())
    return out


def _cut_times(spec: FeatureSpec, df: pd.DataFrame, n_cuts: int, rng: np.random.Generator, schema: Schema) -> list[float]:
    """Cut times that matter: the time of an event whose entity also had an event just before it.

    A random cut rarely lands inside a burst, so a feature that peeks a few minutes ahead would slip
    through. Cutting at the later event of a close same-entity pair puts the earlier event on the
    past side and its neighbour on the future side. Falls back to evenly spaced quantiles.
    """
    t = to_seconds(df[schema.time])
    code = _codes(df[spec.entity])
    order = np.lexsort((t, code))
    c, ts = code[order], t[order]
    gap = np.where((c[1:] == c[:-1]) & (c[1:] >= 0), ts[1:] - ts[:-1], np.inf)
    lo, hi = np.quantile(t, [0.1, 0.9])
    window = WINDOWS.get(spec.window, np.inf)
    limit = 7 * 86400.0 if np.isinf(window) else window
    ok = np.flatnonzero((gap <= limit) & (ts[1:] > lo) & (ts[1:] < hi))
    if ok.size == 0:
        return [float(x) for x in np.quantile(t, [0.3, 0.6, 0.85])]
    pick = rng.choice(ok, size=min(n_cuts, ok.size), replace=False)
    return sorted(float(ts[i + 1]) for i in pick)


def check_point_in_time(
    spec: FeatureSpec,
    df: pd.DataFrame,
    *,
    compile_fn: CompileFn | None = None,
    n_cuts: int = 4,
    seed: int = 0,
    schema: Schema = DEFAULT_SCHEMA,
) -> PitCheck:
    """Prove ``spec`` reads no future event and no label.

    Two experiments on a copy of ``df``: (1) for several cut times, rewrite every event at or after the
    cut (amounts, geo, session, entity ids) and require the feature to be unchanged on all earlier rows;
    (2) shuffle every label and ground-truth column and require the feature to be unchanged everywhere.
    A leaky compiler fails one of them. ``compile_fn`` lets tests inject such a compiler. The proof is
    empirical: it can only catch a read that the chosen cuts expose, which is why cuts sit inside bursts.
    """
    fn: CompileFn = compile_fn or (lambda s, d: compile_feature(s, d, schema))
    rng = np.random.default_rng(seed)
    base = fn(spec, df)
    t = to_seconds(df[schema.time])
    for t_star in _cut_times(spec, df, n_cuts, rng, schema):
        alt = fn(spec, _scramble_future(df, t_star, schema, rng))
        past = t < t_star
        if not np.allclose(base[past], alt[past], equal_nan=True):
            return PitCheck(False, "value changed when later events were rewritten (reads the future)")
    alt = fn(spec, _scramble_labels(df, rng))
    if not np.allclose(base, alt, equal_nan=True):
        return PitCheck(False, "value changed when labels were shuffled (label-derived input)")
    return PitCheck(True)


# ----------------------------------------------------------------------------- proposers
@dataclass
class FeatureContext:
    """What every feature proposer may see."""

    entities: list[str]
    numeric: list[str]
    existing: list[str]
    train_fraud_rate: float
    df_train: pd.DataFrame
    y_train: np.ndarray
    k: int = 6
    seed: int = 0


FeatureProposer = Callable[[FeatureContext], list[Any]]

FEATURE_SYSTEM = "You design point-in-time features for a fraud model. Answer with one JSON array and nothing else."


def feature_prompt(ctx: FeatureContext) -> str:
    """The prompt the LLM feature proposer sends."""
    return (
        f"Propose {ctx.k} new features for a fraud model on payment events. A feature is a typed spec:\n"
        '{"name": text, "entity": one of '
        + json.dumps(ctx.entities)
        + ', "agg": one of '
        + json.dumps(list(AGGS))
        + ', "window": one of '
        + json.dumps(list(WINDOWS))
        + ', "over": null or a column}.\n'
        f"count, ratio and since_prev take no 'over'. sum and mean need over in {json.dumps(ctx.numeric)}. "
        "distinct needs over = a different entity column and window all. since_prev and distinct use window all. "
        "ratio is this event's amount over the entity's mean amount in the window.\n"
        "Every feature is computed from strictly earlier events only. Labels are late and cannot be used.\n"
        f"The model already has {len(ctx.existing)} features, including per-entity counts and amounts over 1h, 24h and 7d, "
        f"the number of prior events, time since the previous event and distinct pairings: {json.dumps(ctx.existing[:40])}.\n"
        f"Training window: {len(ctx.y_train)} events, labelled fraud rate {ctx.train_fraud_rate:.4f}.\n"
        "Return only the JSON array."
    )


def llm_feature_proposer(client: LLMClient, *, temperature: float = 0.0) -> FeatureProposer:
    """A feature proposer backed by ``client``."""

    def propose(ctx: FeatureContext) -> list[Any]:
        r = client.complete(feature_prompt(ctx), system=FEATURE_SYSTEM, temperature=temperature, max_tokens=2500)
        data = extract_json(r.text)
        if isinstance(data, dict):
            data = data.get("features", [data])
        return list(data)

    return propose


def grid_feature_proposer(ctx: FeatureContext) -> list[Any]:
    """Enumerate the whole grammar, rank by training average precision, return the top ``k`` per entity-diverse list."""
    scored: list[tuple[float, dict[str, Any]]] = []
    y = ctx.y_train
    if y.sum() == 0:
        return []
    for e in ctx.entities:
        specs: list[dict[str, Any]] = []
        for w in ("1h", "6h", "24h", "7d", "30d"):
            specs.append({"entity": e, "agg": "count", "window": w})
            specs.append({"entity": e, "agg": "ratio", "window": w})
            for o in ctx.numeric:
                specs.append({"entity": e, "agg": "sum", "window": w, "over": o})
                specs.append({"entity": e, "agg": "mean", "window": w, "over": o})
        specs.append({"entity": e, "agg": "since_prev"})
        specs += [{"entity": e, "agg": "distinct", "over": o} for o in ctx.entities if o != e]
        for sp in specs:
            sp["name"] = f"grid_{e}_{sp['agg']}_{sp.get('window', 'all')}_{sp.get('over') or ''}"
            try:
                f = compile_feature(parse_spec(sp, ctx.entities, ctx.numeric), ctx.df_train)
            except RuleError:
                continue
            f = np.nan_to_num(f, nan=-1.0)
            if np.ptp(f) == 0:
                continue
            scored.append((float(average_precision_score(y, f)), sp))
    scored.sort(key=lambda t: -t[0])
    return [sp for _, sp in scored[: ctx.k]]


def scripted_bad_feature_proposer(ctx: FeatureContext) -> list[Any]:
    """Leaky and useless specs: label reads, a future window, a ground-truth entity, and a duplicate of a built-in feature."""
    e = ctx.entities[0]
    return [
        {"name": "leak: label mean", "entity": e, "agg": "mean", "window": "all", "over": "is_fraud"},
        {"name": "leak: case entity", "entity": "case_id", "agg": "count", "window": "all"},
        {"name": "leak: future window", "entity": e, "agg": "count", "window": "next_7d"},
        {"name": "malformed", "entity": e, "agg": "median", "window": "24h"},
        {"name": "duplicate of built-in", "entity": e, "agg": "count", "window": "24h"},
        {"name": "duplicate of built-in gap", "entity": e, "agg": "since_prev"},
    ][: ctx.k]


# ----------------------------------------------------------------------------- the guard
@dataclass
class FeatureReport:
    """One row per proposed spec with its verdict and lift."""

    table: pd.DataFrame
    base_ap: float
    alpha: float
    kept: dict[str, list[FeatureSpec]] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """One row per proposer: how many specs ended in each status."""
        t = self.table
        g = t.groupby("proposer", sort=False)["status"]
        cols = ["rejected_grammar", "rejected_forbidden", "rejected_leak", "constant", "no_lift", "kept"]
        s = pd.DataFrame({c: g.apply(lambda x, c=c: int((x == c).sum())) for c in cols})
        s.insert(0, "proposed", g.size())
        return s


def _fit_score(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame, seed: int) -> np.ndarray:
    # A few threads are plenty for tens of thousands of rows; on a many-core shared box more threads only thrash.
    with threadpool_limits(limits=4):
        m = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, early_stopping=False, random_state=seed)  # pyright: ignore[reportArgumentType]
        m.fit(Xtr.fillna(-1.0), ytr)
        return m.predict_proba(Xte.fillna(-1.0))[:, 1]


def _weighted_ap(order: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Average precision with integer row weights, given the descending-score ``order`` (no re-sorting)."""
    yw = (y * w)[order]
    seen = np.maximum(np.cumsum(w[order]), 1)
    total = yw.sum()
    return float((yw * (np.cumsum(yw) / seen)).sum() / total) if total > 0 else 0.0


def _paired_bootstrap_ci(
    y: np.ndarray,
    s_new: np.ndarray | list[np.ndarray],
    s_base: np.ndarray | list[np.ndarray],
    level: float,
    n_boot: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> tuple[float, float]:
    """Percentile interval for the change in average precision, paired across both models.

    ``groups`` (one id per test row, for example the day number) resamples whole groups instead of single events, because
    fraud arrives in bursts. ``s_new`` / ``s_base`` may be lists of score vectors from several model seeds: each resample
    draws one model seed for both models, so the interval includes the variance from fitting, not only from the test rows.
    """
    rng = np.random.default_rng(seed)
    n = y.size
    y = y.astype("float64")
    new = s_new if isinstance(s_new, list) else [s_new]
    base = s_base if isinstance(s_base, list) else [s_base]
    o_new = [np.argsort(-s, kind="stable") for s in new]
    o_base = [np.argsort(-s, kind="stable") for s in base]
    gid, n_g = (None, n) if groups is None else (np.unique(groups, return_inverse=True)[1], int(np.unique(groups).size))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        counts = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g)).astype("float64")  # a bootstrap sample as group counts
        w = counts if gid is None else counts[gid]
        j = int(rng.integers(len(new)))
        diffs[b] = _weighted_ap(o_new[j], y, w) - _weighted_ap(o_base[j], y, w)
    a = (1 - level) / 2
    return float(np.quantile(diffs, a)), float(np.quantile(diffs, 1 - a))


def run_feature_guard(
    df: pd.DataFrame,
    proposers: dict[str, FeatureProposer],
    *,
    alpha: float = 0.05,
    cutoff_frac: float = 0.5,
    maturity_days: float = 30.0,
    k: int = 6,
    n_boot: int = 2000,
    seed: int = 0,
    model_seeds: int = 3,
    drop_from_baseline: Sequence[str] | Callable[[str], bool] = (),
    schema: Schema = DEFAULT_SCHEMA,
) -> FeatureReport:
    """Judge feature proposals: parse, prove point-in-time, then require a lift CI above zero.

    The baseline is a gradient-boosted model on the built-in point-in-time features. A candidate adds one
    feature. Lift is the change in average precision on the held-out future window, with a paired bootstrap
    interval at level ``1 - alpha / m`` (Bonferroni over the ``m`` candidates of that proposer). The interval resamples
    whole test days (fraud arrives in bursts) and draws one of ``model_seeds`` fitted models per resample, so it includes
    fitting variance; ``n_boot`` defaults to 2000 so the Bonferroni tail still holds several resamples. The reported lift is the
    mean over the model seeds. ``drop_from_baseline`` removes columns (names, or a predicate on the column name) from the baseline
    table: removing a known-useful feature family and watching the guard keep a proposal that restores it is the positive control.
    """
    t = to_seconds(df[schema.time])
    lo, hi = float(t.min()), float(t.max())
    cutoff, test_end = lo + cutoff_frac * (hi - lo), hi - maturity_days * 86400.0
    if test_end <= cutoff:
        raise ValueError("maturity_days leaves no test window; lower it or use a longer horizon")
    split = honest_split(df, cutoff=cutoff, test_end=test_end, immature="negative", schema=schema)
    X = build_features(df, schema=schema, cumulative_counts=True)  # cassettes were recorded on these columns
    drop = (lambda c: c in set(drop_from_baseline)) if not callable(drop_from_baseline) else drop_from_baseline
    X = X[[c for c in X.columns if not drop(c)]]
    entities = schema.entity_columns(df)
    numeric = [c for c in NUMERIC_OVER if c in df.columns or c == "amount"]
    ctx = FeatureContext(entities, numeric, list(X.columns), float(split.y_train.mean()), df.iloc[split.train_idx],
                         split.y_train, k=k, seed=seed)  # fmt: skip
    ytest = split.y_test
    seeds = [seed + 1000 * i for i in range(max(1, model_seeds))]
    base_scores = [_fit_score(X.iloc[split.train_idx], split.y_train, X.iloc[split.test_idx], s) for s in seeds]
    base_ap = float(np.mean([average_precision_score(ytest, b) for b in base_scores]))
    test_day = np.floor(to_seconds(df[schema.time]).astype("float64")[split.test_idx] / 86400.0).astype(int)
    rows: list[dict[str, Any]] = []
    kept: dict[str, list[FeatureSpec]] = {p: [] for p in proposers}
    for pname, propose in proposers.items():
        try:
            raw = propose(ctx)
        except Exception as exc:
            rows.append(_frow(pname, "<proposer failed>", "", "rejected_grammar", f"{type(exc).__name__}: {exc}"[:200]))
            continue
        ok: list[tuple[int, FeatureSpec, np.ndarray]] = []
        seen: set[tuple] = set()
        for item in raw[: k * 3]:
            try:
                spec = parse_spec(item, entities, numeric)
            except RuleError as exc:
                nm = item.get("name", "") if isinstance(item, dict) else ""
                rows.append(_frow(pname, nm, json.dumps(item, default=str)[:140], f"rejected_{exc.category}", str(exc)))
                continue
            if spec.key() in seen:
                continue
            seen.add(spec.key())
            chk = check_point_in_time(spec, df, seed=seed, schema=schema)
            if not chk.ok:
                rows.append(_frow(pname, spec.name, _spec_text(spec), "rejected_leak", chk.reason))
                continue
            rows.append(_frow(pname, spec.name, _spec_text(spec), "pending", ""))
            ok.append((len(rows) - 1, spec, compile_feature(spec, df, schema)))
        level = 1 - alpha / max(1, len(ok))
        for ridx, spec, vals in ok:
            if np.ptp(np.nan_to_num(np.asarray(vals, dtype="float64"), nan=-1.0)) == 0:
                rows[ridx].update(status="constant", reason="the feature takes one value on every row, so it cannot add signal")
                continue
            Xc = X.copy()
            Xc[spec.name] = vals
            sc = [_fit_score(Xc.iloc[split.train_idx], split.y_train, Xc.iloc[split.test_idx], s) for s in seeds]
            ap = float(np.mean([average_precision_score(ytest, v) for v in sc]))
            lo_ci, hi_ci = _paired_bootstrap_ci(ytest, sc, base_scores, level, n_boot, seed, test_day)
            keep = lo_ci > 0
            rows[ridx].update(ap=ap, lift=ap - base_ap, lift_low=lo_ci, lift_high=hi_ci,
                              status="kept" if keep else "no_lift",
                              reason="" if keep else f"lift CI [{lo_ci:+.4f}, {hi_ci:+.4f}] does not clear zero")  # fmt: skip
            if keep:
                kept[pname].append(spec)
    return FeatureReport(pd.DataFrame(rows, columns=list(_frow("", "", "", "", ""))), base_ap, alpha, kept)


def _spec_text(s: FeatureSpec) -> str:
    what = "amount" if s.agg == "ratio" else (s.over or "events")
    return f"{s.agg}({what}) of {s.entity} over {s.window}"


def _frow(proposer: str, name: str, text: str, status: str, reason: str) -> dict[str, Any]:
    return {"proposer": proposer, "name": name, "spec": text, "status": status, "reason": reason,
            "ap": np.nan, "lift": np.nan, "lift_low": np.nan, "lift_high": np.nan}  # fmt: skip
