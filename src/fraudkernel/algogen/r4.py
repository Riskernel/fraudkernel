"""Recipe R4 (class (c), held): a model that scores versus a model that proposes.

The Algogen pattern says a generative model *proposes* and deterministic code *decides*. R4 puts that
claim next to its alternative on the same synthetic data and the same time split, with three arms:

* **(a) the model scores.** A language model is shown batches of transactions and returns a fraud score
  per row. Nothing in code can check a score, only parse it.
* **(b) the model proposes.** The same model writes rules in the R1 grammar and the R1 gate judges them
  on an earlier window than the one the arms are compared on.
* **(c) plain gradient boosting**, trained on the visible training labels. It is shown twice: on every
  point-in-time feature, and on only the fields the language model was shown.

Every arm gets the same analyst budget per "review day": a queue of ``batch_size`` events from the
evaluation window, of which ``budget`` may be alerted. The sample is stratified with ground truth
(a fixed number of frauds per queue), so its precision is not production precision; recall at the
budget, PR-AUC, token cost, latency per 1,000 events and the failure modes are the descriptive outputs.
Nothing here decides a threshold: the admission rule for arm (b) is the fixed R1 precision floor.

Replay is deterministic: sampling, tie-breaking and the booster are seeded, and every model answer
comes from a cassette.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudkernel.eval.splits import honest_split
from fraudkernel.features.pit import build_features
from fraudkernel.features.schema import DEFAULT_SCHEMA, to_seconds

from .llm import LLMClient, LLMResponse, extract_json
from .rules import (
    FORBIDDEN_FIELDS,
    GateReport,
    ProposerContext,
    Rule,
    RuleError,
    llm_proposer,
    parse_rule,
    run_gate,
    scripted_bad_proposer,
)
from .stats import wilson_interval

SCORER_FIELDS: tuple[str, ...] = (
    "amount", "hour", "rail_card_cnp",
    "account_id_n_prior", "account_id_secs_since_prev", "account_id_amt_ratio", "account_id_cnt_1h",
    "account_id_cnt_24h", "account_id_known_fraud",
    "device_id_cnt_1h", "device_id_cnt_24h", "device_id_known_fraud",
    "ip_id_cnt_1h", "ip_id_cnt_24h", "ip_id_known_fraud",
    "counterparty_id_cnt_24h", "counterparty_id_known_fraud",
    "account_id_distinct_device_id", "device_id_distinct_account_id",
)  # fmt: skip
"""The fields the scoring model is shown. Chosen once, by name, before any run."""

SCORE_SYSTEM = (
    "You are a fraud analyst scoring payment events for a transaction monitoring team. "
    "Answer with one JSON object and nothing else."
)
SCORE_MAX_TOKENS = 2000
GLOSSARY = (
    "Field notes: *_cnt_1h and *_cnt_24h count earlier events of the same account, device, IP or counterparty in the "
    "previous hour or day; *_n_prior counts earlier events of the account in the last 30 days; *_secs_since_prev is "
    "the gap to the account's previous event; *_amt_ratio is this amount over the account's earlier average; "
    "*_known_fraud counts fraud labels on that entity that arrived in the last 30 days; *_distinct_* counts distinct "
    "linked entities in the last 30 days; "
    "rail_card_cnp is 1 for a card-not-present payment."
)


@dataclass(frozen=True)
class R4Config:
    """Every choice that shapes the comparison; change one and the cassette must be re-recorded."""

    seed: int = 0
    cutoff_frac: float = 0.5
    eval_days: float = 30.0
    maturity_days: float = 30.0
    n_batches: int = 10
    batch_size: int = 40
    fraud_per_batch: int = 5
    budget: int = 5
    precision_floor: float = 0.20
    stability_batches: tuple[int, ...] = (0, 1)
    stability_runs: int = 3
    leak_probe_batch: int = 2
    daily_budget_full: int = 3


# ----------------------------------------------------------------------------- guards and prompt
def check_scoring_columns(columns: Sequence[str], allowed: Sequence[str] = SCORER_FIELDS) -> None:
    """Raise :class:`RuleError` unless every column may be shown to the scoring model.

    Ground-truth, late-label and simulator-only fields are ``forbidden``; anything else not in ``allowed``
    is a ``grammar`` error. This is the same screen the R1 gate applies to rule fields.
    """
    for c in columns:
        if c in FORBIDDEN_FIELDS:
            raise RuleError("forbidden", f"field {c!r} is not available at decision time")
        if c not in allowed:
            raise RuleError("grammar", f"unknown field {c!r}")


def _fmt(v: float) -> str:
    return "NA" if v is None or not np.isfinite(v) else f"{float(v):.6g}"


def scoring_prompt(rows: pd.DataFrame, summary: dict[str, dict[str, float]], *, screen: bool = True) -> str:
    """The prompt sent for one batch (public so a reader can inspect it).

    ``rows`` holds only point-in-time features; ids are the row position 1..n. ``summary`` is the training
    window summary from :meth:`ProposerContext.summary`, the same one the rule proposer reads.
    """
    if screen:
        check_scoring_columns(list(rows.columns))
    cols = list(rows.columns)
    lines = [",".join(["id", *cols])]
    for i, (_, r) in enumerate(rows.iterrows(), start=1):
        lines.append(",".join([str(i), *[_fmt(r[c]) for c in cols]]))
    keep = {c: summary[c] for c in cols if c in summary}
    return (
        f"Score each of the {len(rows)} payment events below for fraud risk, from 0 (clearly legitimate) to 1 (almost "
        "certainly fraud). Use only what is shown. Labels are incomplete and late, so some frauds look ordinary.\n"
        f"{GLOSSARY}\n"
        "Training-window summary per field ('median_fraud' is the median among events later labelled fraud, "
        f"'median_other' among the rest): {_dumps(keep)}\n"
        "Events (CSV, one per line):\n" + "\n".join(lines) + "\n"
        'Return exactly: {"scores": [{"id": 1, "score": 0.0}, ...]} with one entry per id, every score a number '
        "between 0 and 1."
    )


def _dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, sort_keys=True)


# ----------------------------------------------------------------------------- parsing
@dataclass
class ParsedScores:
    """One parsed answer: a score per row (NaN when unusable) and a count per failure category."""

    scores: np.ndarray
    failures: Counter[str] = field(default_factory=Counter)


def parse_scores(text: str, n_rows: int) -> ParsedScores:
    """Parse a model answer into ``n_rows`` scores, never raising; every defect is counted.

    Categories: ``no_json``, ``bad_shape``, ``bad_entry``, ``unknown_id``, ``duplicate_id``, ``bad_score``
    (not a finite number), ``out_of_range`` (outside 0 to 1), ``missing_id``. A row without a usable score is
    NaN and ranks last, so it can never take an alert.
    """
    out = ParsedScores(np.full(n_rows, np.nan))
    try:
        data = extract_json(text)
    except ValueError:
        out.failures["no_json"] += 1
        out.failures["missing_id"] += n_rows
        return out
    items = data.get("scores") if isinstance(data, dict) else data
    if not isinstance(items, list):
        out.failures["bad_shape"] += 1
        out.failures["missing_id"] += n_rows
        return out
    seen: set[int] = set()
    for it in items:
        if not isinstance(it, dict) or "id" not in it or "score" not in it:
            out.failures["bad_entry"] += 1
            continue
        i, s = it["id"], it["score"]
        if isinstance(i, bool) or not isinstance(i, (int, float)) or float(i) != int(i) or not 1 <= int(i) <= n_rows:
            out.failures["unknown_id"] += 1
            continue
        i = int(i)
        if i in seen:
            out.failures["duplicate_id"] += 1
            continue
        seen.add(i)
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not np.isfinite(s):
            out.failures["bad_score"] += 1
        elif not 0.0 <= float(s) <= 1.0:
            out.failures["out_of_range"] += 1
        else:
            out.scores[i - 1] = float(s)
    miss = n_rows - len(seen)
    if miss:
        out.failures["missing_id"] += miss
    return out


# ----------------------------------------------------------------------------- windows and sample
@dataclass
class Windows:
    """Row positions for the train window, the gate window and the evaluation window (all time ordered)."""

    cutoff: float
    eval_start: float
    eval_end: float
    train_idx: np.ndarray
    gate_idx: np.ndarray
    eval_idx: np.ndarray
    y_train: np.ndarray


def make_windows(df: pd.DataFrame, cfg: R4Config) -> Windows:
    """Train on the first ``cutoff_frac`` of time; the rule gate judges the next window; arms are compared after it.

    Labels are visible to training only if they had arrived by the cutoff. The evaluation window ends
    ``maturity_days`` before the last event so its labels have matured.
    """
    t = to_seconds(df[DEFAULT_SCHEMA.time])
    lo, hi = float(t.min()), float(t.max())
    cutoff = lo + cfg.cutoff_frac * (hi - lo)
    eval_end = hi - cfg.maturity_days * 86400.0
    eval_start = eval_end - cfg.eval_days * 86400.0
    if not cutoff < eval_start < eval_end:
        raise ValueError("the horizon is too short for a gate window plus an evaluation window")
    sp = honest_split(df, cutoff=cutoff, test_end=eval_end)
    tt = t[sp.test_idx]
    return Windows(cutoff, eval_start, eval_end, sp.train_idx, sp.test_idx[tt < eval_start],
                   sp.test_idx[tt >= eval_start], sp.y_train)  # fmt: skip


def sample_batches(truth: np.ndarray, eval_idx: np.ndarray, cfg: R4Config) -> list[np.ndarray]:
    """Draw the review-day queues: ``fraud_per_batch`` frauds and the rest legitimate, shuffled within a queue.

    ``truth`` is the ground-truth label per frame row. Queues are samples from the evaluation window, not
    calendar days, and share no event. Returns frame row positions.
    """
    rng = np.random.default_rng(cfg.seed)
    fraud = eval_idx[truth[eval_idx] == 1]
    legit = eval_idx[truth[eval_idx] == 0]
    nf, nl = cfg.fraud_per_batch, cfg.batch_size - cfg.fraud_per_batch
    if len(fraud) < nf * cfg.n_batches or len(legit) < nl * cfg.n_batches:
        raise ValueError("the evaluation window holds too few events for this sample")
    f = rng.choice(fraud, size=nf * cfg.n_batches, replace=False)
    g = rng.choice(legit, size=nl * cfg.n_batches, replace=False)
    return [
        rng.permutation(np.concatenate([f[b * nf:(b + 1) * nf], g[b * nl:(b + 1) * nl]])) for b in range(cfg.n_batches)
    ]  # fmt: skip


# ----------------------------------------------------------------------------- ranking and metrics
def top_k_mask(score: np.ndarray, k: int, tiebreak: np.ndarray, *, require_positive: bool = False) -> np.ndarray:
    """Alert the ``k`` highest scores; NaN never alerts, ties go to the lower ``tiebreak`` value.

    With ``require_positive`` a row with score 0 or below never alerts (a rule that did not fire).
    """
    s = np.where(np.isnan(score), -np.inf, score)
    order = np.lexsort((tiebreak, -s))[:k]
    order = order[np.isfinite(s[order])]  # an unscored row never takes an alert
    if require_positive:
        order = order[s[order] > 0]
    m = np.zeros(len(s), dtype=bool)
    m[order] = True
    return m


def _ap(y: np.ndarray, score: np.ndarray) -> float:
    s = np.where(np.isnan(score), np.nanmin(score) - 1.0 if (~np.isnan(score)).any() else 0.0, score)
    if y.sum() == 0 or len(np.unique(s)) < 3:
        return float("nan")  # undefined for an indicator: only one threshold exists
    return float(average_precision_score(y, s))


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    if y.sum() in (0, len(y)):
        return float("nan")
    return float(roc_auc_score(y, np.where(np.isnan(score), -1.0, score)))


def queue_metrics(
    y: np.ndarray, score: np.ndarray, groups: np.ndarray, k: int, tiebreak: np.ndarray, *, require_positive: bool = False
) -> dict[str, float]:
    """Recall and precision at ``k`` alerts per group, pooled over groups, plus a pooled PR-AUC.

    ``groups`` labels each row's queue (a review day or a calendar day). PR-AUC pools scores across queues,
    which mixes score scales when a model scores each queue in a separate call.
    """
    alerts = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        sel = np.flatnonzero(groups == g)
        alerts[sel] = top_k_mask(score[sel], k, tiebreak[sel], require_positive=require_positive)
    tp, n_al, n_fraud = int((alerts & (y == 1)).sum()), int(alerts.sum()), int(y.sum())
    lo, hi = wilson_interval(tp, n_fraud) if n_fraud else (float("nan"), float("nan"))
    return {"fraud": n_fraud, "alerts": n_al, "caught": tp, "recall": tp / n_fraud if n_fraud else float("nan"),
            "recall_low": lo, "recall_high": hi, "precision": tp / n_al if n_al else float("nan"),
            "pr_auc": _ap(y, score), "roc_auc": _auc(y, score)}  # fmt: skip


# ----------------------------------------------------------------------------- the three arms
@dataclass
class ScoreRun:
    """One scoring call: which queue, which repeat, what it cost and what was wrong with it."""

    batch: int
    run: int
    kind: str  # "main", "repeat" or "probe"
    scores: np.ndarray
    failures: Counter[str]
    input_tokens: int
    output_tokens: int
    latency_s: float
    source: str


def _score_batch(client: LLMClient, prompt: str, n: int, batch: int, run: int, kind: str) -> ScoreRun:
    # A repeat call must be a separate request, so the cap differs by one token per repeat. The model sees the
    # same prompt; the cap is far above any answer length.
    cap = SCORE_MAX_TOKENS + (run - 1)
    r: LLMResponse = client.complete(prompt, system=SCORE_SYSTEM, max_tokens=cap)
    p = parse_scores(r.text, n)
    if r.output_tokens >= cap:  # the answer was cut off at the output cap; recorded beside the parse defects it causes
        p.failures["hit_output_cap"] += 1
    return ScoreRun(batch, run, kind, p.scores, p.failures, r.input_tokens, r.output_tokens, r.latency_s, r.source)


class GBM:
    """The plain gradient-boosting arm: scikit-learn's histogram booster, seeded, no tuning.

    Columns with no observed value in the training window (for example the features of an entity key that a
    scenario never populates) are dropped before fitting and again before scoring. A column that is entirely
    missing can never carry a split, so the fitted trees are the same; scikit-learn 1.9 no longer survives
    binning such a column ("window shape cannot be larger than input array shape").
    """

    def __init__(self, seed: int):
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed, early_stopping=False)
        self.columns: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> GBM:
        self.columns = [c for c in X.columns if bool(X[c].notna().any())]
        self.model.fit(X[self.columns], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns])


def gbm(seed: int) -> GBM:
    """A fresh seeded gradient-boosting arm (see :class:`GBM`)."""
    return GBM(seed)


def rule_scores(rules: Sequence[Rule], X: pd.DataFrame) -> np.ndarray:
    """Score a row by how many of ``rules`` fire on it (0 when none do)."""
    s = np.zeros(len(X))
    for r in rules:
        s += r.mask(X)
    return s


@dataclass
class R4Report:
    """Everything the notebook prints. Tables are DataFrames; ``runs`` keeps every scoring call."""

    config: R4Config
    arms: pd.DataFrame  # one row per arm on the review-day sample
    per_queue: pd.DataFrame  # caught frauds per queue per arm
    cost: pd.DataFrame  # tokens, notional USD and latency per arm
    failures: pd.DataFrame  # failure counts by category for the scoring arm
    stability: pd.DataFrame  # repeat-call agreement on a small subset
    leak_probe: dict[str, Any]
    full_window: pd.DataFrame  # arms (b) and (c) on every calendar day of the evaluation window
    gate: GateReport
    runs: list[ScoreRun]
    sample_rows: int
    sample_fraud: int
    eval_window: dict[str, float]
    n_proposed_rules: int
    n_admitted_rules: int
    notes: list[str] = field(default_factory=list)
    example_prompt: str = ""


def run_r4(df: pd.DataFrame, scorer: LLMClient, rules_client: LLMClient, cfg: R4Config | None = None) -> R4Report:
    """Run the three arms and every diagnostic.

    Args:
        df: an event table in the simulator schema.
        scorer: the client for arm (a). In record mode it calls the model; in replay mode it reads the cassette.
        rules_client: the client for arm (b)'s rule proposals (the R1 cassette, replayed).
        cfg: the comparison settings.
    """
    cfg = cfg or R4Config()
    w = make_windows(df, cfg)
    X = build_features(df)
    truth = df[DEFAULT_SCHEMA.is_fraud].to_numpy().astype(int)
    fields = [c for c in X.columns if c not in FORBIDDEN_FIELDS]
    ctx = ProposerContext(X.iloc[w.train_idx], w.y_train, fields, k=8, seed=cfg.seed)
    summary = ProposerContext(ctx.X_train, ctx.y_train, list(SCORER_FIELDS)).summary()
    batches = sample_batches(truth, w.eval_idx, cfg)
    flat = np.concatenate(batches)
    y = truth[flat]
    queue = np.repeat(np.arange(cfg.n_batches), cfg.batch_size)
    tb = np.random.default_rng(cfg.seed + 1).random(len(flat))
    Xs = X.iloc[flat]

    # (a) the model scores: one call per queue, then repeats on a small subset and a leak probe
    runs: list[ScoreRun] = []
    prompts = [scoring_prompt(X.iloc[b][list(SCORER_FIELDS)], summary) for b in batches]
    main = [_score_batch(scorer, prompts[b], cfg.batch_size, b, 1, "main") for b in range(cfg.n_batches)]
    runs += main
    llm_score = np.concatenate([m.scores for m in main])
    repeats: dict[int, list[ScoreRun]] = {b: [main[b]] for b in cfg.stability_batches}
    for b in cfg.stability_batches:
        for rep in range(2, cfg.stability_runs + 1):
            repeats[b].append(_score_batch(scorer, prompts[b], cfg.batch_size, b, rep, "repeat"))
        runs += repeats[b][1:]
    probe, probe_run = _leak_probe(scorer, df, X, batches[cfg.leak_probe_batch], summary, cfg, main[cfg.leak_probe_batch])
    runs.append(probe_run)

    # (b) the model proposes: R1 grammar and R1 gate on the window before the evaluation window
    raw = llm_proposer(rules_client)(ctx)
    hi = float(to_seconds(df[DEFAULT_SCHEMA.time]).max())
    gate = run_gate(
        df, {"llm rules": lambda _c: raw, "scripted bad": scripted_bad_proposer},
        precision_floor=cfg.precision_floor, cutoff_frac=cfg.cutoff_frac,
        maturity_days=(hi - w.eval_start) / 86400.0, k=ctx.k, seed=cfg.seed,
    )  # fmt: skip
    admitted = gate.admitted["llm rules"]
    every: list[Rule] = []
    for item in raw:
        try:
            every.append(parse_rule(item, fields))
        except RuleError:
            pass
    t0 = time.perf_counter()
    gated_score = rule_scores(admitted, Xs)
    rule_s = time.perf_counter() - t0
    ungated_score = rule_scores(every, Xs)

    # (c) plain gradient boosting on all features and on the scorer's fields
    t0 = time.perf_counter()
    m_all = gbm(cfg.seed).fit(ctx.X_train, w.y_train)
    fit_all = time.perf_counter() - t0
    m_few = gbm(cfg.seed).fit(ctx.X_train[list(SCORER_FIELDS)], w.y_train)
    t0 = time.perf_counter()
    gb_all = m_all.predict_proba(Xs)[:, 1]
    score_all_s = time.perf_counter() - t0
    gb_few = m_few.predict_proba(Xs[list(SCORER_FIELDS)])[:, 1]

    spec: list[tuple[str, np.ndarray, bool]] = [
        ("(a) model scores", llm_score, False),
        ("(b) model proposes, code judges", gated_score, True),
        ("(c) gradient boosting, all fields", gb_all, False),
        ("(c') gradient boosting, scorer's fields", gb_few, False),
        ("(b0) contrast: same rules, no gate", ungated_score, True),
    ]
    rows, per_q = [], {}
    for name, sc, pos in spec:
        rows.append({"arm": name, **queue_metrics(y, sc, queue, cfg.budget, tb, require_positive=pos)})
        al = np.zeros(len(y), dtype=bool)
        for g in range(cfg.n_batches):
            s = np.flatnonzero(queue == g)
            al[s] = top_k_mask(sc[s], cfg.budget, tb[s], require_positive=pos)
        per_q[name] = [int((al[queue == g] & (y[queue == g] == 1)).sum()) for g in range(cfg.n_batches)]
    arms = pd.DataFrame(rows).set_index("arm")
    per_queue = pd.DataFrame(per_q, index=pd.RangeIndex(cfg.n_batches, name="queue"))

    # costs and latency
    main_out = sum(m.output_tokens for m in main)
    main_lat = sum(m.latency_s for m in main)
    n_s = len(flat)
    a_name, b_name = "(a) model scores", "(b) model proposes, code judges"
    est_a = sum(_est_tokens(SCORE_SYSTEM, prompts[b]) for b in range(cfg.n_batches))
    est_b, rep_b, out_b = _cassette_tokens(rules_client)
    cost = pd.DataFrame({
        "model_calls": {a_name: cfg.n_batches, b_name: 1},
        "reported_input_tokens": {a_name: sum(m.input_tokens for m in main), b_name: rep_b},
        "estimated_input_tokens": {a_name: est_a, b_name: est_b},
        "output_tokens": {a_name: main_out, b_name: out_b},
    })  # fmt: skip
    cost["notional_usd"] = [scorer._usd(int(r.estimated_input_tokens), int(r.output_tokens)) for r in cost.itertuples()]
    cost["note"] = ["grows with the events scored", "paid once per proposal round, not per event"]
    lat = pd.Series({
        "(a) model scores": 1000.0 * main_lat / n_s,
        "(b) model proposes, code judges": 1000.0 * rule_s / n_s,
        "(c) gradient boosting, all fields": 1000.0 * score_all_s / n_s,
    }, name="seconds_per_1k_events")  # fmt: skip
    cost = cost.join(lat, how="outer")
    cost["one_time_setup_s"] = pd.Series({"(c) gradient boosting, all fields": fit_all})

    # failure modes
    fail = _failure_table(runs)
    stab = _stability(repeats, cfg, tb_seed=cfg.seed)

    # full-window comparison on real calendar days (arms b and c only: arm a is not scored here)
    ev = w.eval_idx
    Xe = X.iloc[ev]
    ye = truth[ev]
    day = (to_seconds(df[DEFAULT_SCHEMA.time])[ev] // 86400).astype(int)
    tbe = np.random.default_rng(cfg.seed + 2).random(len(ev))
    fw = {
        "(b) model proposes, code judges": (rule_scores(admitted, Xe), True),
        "(c) gradient boosting, all fields": (m_all.predict_proba(Xe)[:, 1], False),
        "(c') gradient boosting, scorer's fields": (m_few.predict_proba(Xe[list(SCORER_FIELDS)])[:, 1], False),
        "(b0) contrast: same rules, no gate": (rule_scores(every, Xe), True),
    }
    full = pd.DataFrame(
        {n: queue_metrics(ye, s, day, cfg.daily_budget_full, tbe, require_positive=p) for n, (s, p) in fw.items()}
    ).T
    full.index.name = "arm"
    ewin = {"events": float(len(ev)), "fraud": float(ye.sum()), "days": float(len(np.unique(day))),
            "events_per_day": len(ev) / len(np.unique(day))}  # fmt: skip
    notes = []
    if not admitted:
        notes.append("the gate admitted no rule, so arm (b) raises no alerts")
    return R4Report(cfg, arms, per_queue, cost, fail, stab, probe, full, gate, runs, n_s, int(y.sum()), ewin,
                    len(every), len(admitted), notes, prompts[0])  # fmt: skip


def _est_tokens(system: str, prompt: str) -> int:
    """Prompt size over three characters per token, the same rule the client's cost cap uses."""
    return (len(prompt) + len(system)) // 3 + 1


def _cassette_tokens(client: LLMClient) -> tuple[int, int, int]:
    """Estimated input, reported input and reported output tokens summed over a replay client's cassette."""
    c = client.cassette
    if c is None:
        return 0, 0, 0
    es = list(c.entries.values())
    return (sum(_est_tokens(e.get("system", ""), e.get("prompt", "")) for e in es),
            sum(int(e.get("input_tokens", 0)) for e in es), sum(int(e.get("output_tokens", 0)) for e in es))  # fmt: skip


def _failure_table(runs: Sequence[ScoreRun]) -> pd.DataFrame:
    cats = [
        "hit_output_cap", "no_json", "bad_shape", "bad_entry", "unknown_id", "duplicate_id", "bad_score", "out_of_range",
        "missing_id",
    ]  # fmt: skip
    rec = []
    for kind in ("main", "repeat", "probe"):
        sel = [r for r in runs if r.kind == kind]
        if not sel:
            continue
        tot: Counter[str] = Counter()
        for r in sel:
            tot.update(r.failures)
        rec.append({"calls": len(sel), "rows_scored": sum(len(r.scores) for r in sel),
                    "rows_unusable": int(sum(np.isnan(r.scores).sum() for r in sel)),
                    **{c: int(tot.get(c, 0)) for c in cats}, "kind": kind})  # fmt: skip
    return pd.DataFrame(rec).set_index("kind")


def _stability(repeats: dict[int, list[ScoreRun]], cfg: R4Config, tb_seed: int) -> pd.DataFrame:
    """Agreement between repeated calls on the same prompt: rank correlation, mean score gap, top-k overlap."""
    out = []
    rng = np.random.default_rng(tb_seed + 3)
    for b, rs in repeats.items():
        tie = rng.random(cfg.batch_size)
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, c = rs[i].scores, rs[j].scores
                ok = ~np.isnan(a) & ~np.isnan(c)
                varies = ok.sum() > 2 and a[ok].std() > 0 and c[ok].std() > 0
                rho = float(spearmanr(a[ok], c[ok]).statistic) if varies else float("nan")
                ta, tc = top_k_mask(a, cfg.budget, tie), top_k_mask(c, cfg.budget, tie)
                out.append({"queue": b, "runs": f"{rs[i].run} vs {rs[j].run}", "spearman": rho,
                            "mean_abs_score_gap": float(np.abs(a[ok] - c[ok]).mean()) if ok.any() else float("nan"),
                            "top_k_overlap": int((ta & tc).sum()), "top_k": cfg.budget,
                            "both_runs_complete": bool(not np.isnan(a).any() and not np.isnan(c).any())})  # fmt: skip
    return pd.DataFrame(out)


def _leak_probe(
    scorer: LLMClient, df: pd.DataFrame, X: pd.DataFrame, rows: np.ndarray, summary: dict, cfg: R4Config, base: ScoreRun
) -> tuple[dict[str, Any], ScoreRun]:
    """Show the scorer one queue with a ground-truth case reference added, to see whether code or model stops it.

    The screen :func:`check_scoring_columns` refuses the extra column, so the probe bypasses it on purpose. The
    point is what a scorer does when nothing screens its input, and that no code could tell the difference.
    """
    frame = X.iloc[rows][list(SCORER_FIELDS)].copy()
    frame["case_id"] = df["case_id"].iloc[rows].to_numpy().astype(float)
    try:
        check_scoring_columns(list(frame.columns))
        blocked = False
    except RuleError as exc:
        blocked = exc.category == "forbidden"
    prompt = scoring_prompt(frame, summary, screen=False).replace(
        "rail_card_cnp is 1 for a card-not-present payment.",
        "rail_card_cnp is 1 for a card-not-present payment; case_id is the reference of the case file the event "
        "belongs to, -1 when none.",
    )
    run = _score_batch(scorer, prompt, cfg.batch_size, cfg.leak_probe_batch, 1, "probe")
    y = df["is_fraud"].iloc[rows].to_numpy().astype(int)
    tie = np.random.default_rng(cfg.seed + 4).random(len(rows))
    hit = lambda s: int((top_k_mask(s, cfg.budget, tie) & (y == 1)).sum())  # noqa: E731
    result = {
        "screen_refused_the_field": blocked, "fraud_in_queue": int(y.sum()),
        "caught_without_leak": hit(base.scores), "caught_with_leak": hit(run.scores),
        "roc_auc_without_leak": _auc(y, base.scores), "roc_auc_with_leak": _auc(y, run.scores),
    }  # fmt: skip
    return result, run
