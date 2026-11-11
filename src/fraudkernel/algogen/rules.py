"""Recipe R1: a rule proposer and an honest backtest gate.

The Algogen™ pattern in one paragraph: a generative model *proposes*, deterministic code *decides*.
Here the proposer writes fraud rules in a small closed grammar. A rule is never executed as code:
it is parsed into typed conditions, screened for forbidden fields, evaluated vectorised on a held
out future window, and admitted only if its precision beats a fixed floor chosen by the user, with
the whole batch corrected for multiple testing and a Wilson lower bound on top.

Three proposers get the identical :class:`ProposerContext`: the LLM (:func:`llm_proposer`), a plain
enumerator (:func:`enumerator_proposer`) and a scripted bad proposer (:func:`scripted_bad_proposer`)
that tries leaks and overfitting. Dollar cost is reported as a descriptive column and never decides.
"""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.columns import IDENTIFIER_COLUMNS, LABEL_PROCESS_COLUMNS, TRUTH_COLUMNS
from fraudkernel.eval.splits import honest_split
from fraudkernel.features.pit import build_features
from fraudkernel.features.schema import DEFAULT_SCHEMA, Schema, to_seconds

from .llm import LLMClient, extract_json
from .stats import adjust, precision_pvalue, wilson_interval

OPS: dict[str, Callable[[Any, Any], Any]] = {
    ">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt,
}  # fmt: skip
MAX_CONDITIONS = 3

# Anything the simulator knows only because it is the simulator, or that arrives after the decision.
FORBIDDEN_FIELDS = frozenset({*TRUTH_COLUMNS, *LABEL_PROCESS_COLUMNS, *IDENTIFIER_COLUMNS})


class RuleError(ValueError):
    """A proposed rule was rejected; ``category`` is ``"grammar"`` or ``"forbidden"``."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class Condition:
    """One comparison of a numeric field against a number."""

    field: str
    op: str
    value: float

    def mask(self, X: pd.DataFrame) -> np.ndarray:
        """Boolean mask of the rows that satisfy this clause (NaN never satisfies)."""
        col = X[self.field].to_numpy("float64")
        with np.errstate(invalid="ignore"):
            return np.asarray(OPS[self.op](col, self.value)) & ~np.isnan(col)

    def text(self) -> str:
        """Human-readable form of this clause."""
        return f"{self.field} {self.op} {self.value:g}"


@dataclass(frozen=True)
class Rule:
    """An AND of 1 to 3 conditions. Evaluated by :meth:`mask`, never by ``eval``."""

    conditions: tuple[Condition, ...]
    name: str = ""

    def mask(self, X: pd.DataFrame) -> np.ndarray:
        """Boolean mask of the rows that satisfy this clause (NaN never satisfies)."""
        m = np.ones(len(X), dtype=bool)
        for c in self.conditions:
            m &= c.mask(X)
        return m

    def text(self) -> str:
        """Human-readable form of this clause."""
        return " AND ".join(c.text() for c in self.conditions)


def parse_rule(obj: Any, allowed_fields: Sequence[str], protected: Sequence[str] = ()) -> Rule:
    """Turn one JSON-like proposal into a :class:`Rule` or raise :class:`RuleError`.

    Grammar: ``{"name": str?, "if": [{"field": str, "op": ">=|<=|>|<", "value": number}, ...]}`` with one
    to three conditions. Unknown keys, non-numeric values, unknown ops and unknown fields are grammar
    errors; ground-truth, late-label and ``protected`` fields are forbidden-field errors.
    """
    if not isinstance(obj, dict):
        raise RuleError("grammar", "a rule must be a JSON object")
    extra = set(obj) - {"name", "if"}
    if extra:
        raise RuleError("grammar", f"unknown keys {sorted(extra)}")
    conds = obj.get("if")
    if not isinstance(conds, list) or not 1 <= len(conds) <= MAX_CONDITIONS:
        raise RuleError("grammar", f"'if' must list 1 to {MAX_CONDITIONS} conditions")
    forbidden = FORBIDDEN_FIELDS | set(protected)
    parsed: list[Condition] = []
    for c in conds:
        if not isinstance(c, dict) or set(c) != {"field", "op", "value"}:
            raise RuleError("grammar", "each condition needs exactly field, op, value")
        f, op, v = c["field"], c["op"], c["value"]
        if not isinstance(f, str):
            raise RuleError("grammar", "field must be a string")
        if f in forbidden:
            raise RuleError("forbidden", f"field {f!r} is not available at decision time")
        if f not in allowed_fields:
            raise RuleError("grammar", f"unknown field {f!r}")
        if op not in OPS:
            raise RuleError("grammar", f"op must be one of {sorted(OPS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise RuleError("grammar", "value must be a finite number")
        parsed.append(Condition(f, op, float(v)))
    return Rule(tuple(parsed), str(obj.get("name", ""))[:80])


# ----------------------------------------------------------------------------- shared information
@dataclass
class ProposerContext:
    """Everything every proposer may see: the training window only, with labels that had arrived."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    fields: list[str]
    k: int = 8
    seed: int = 0
    min_support: int = 20

    def summary(self) -> dict[str, dict[str, float]]:
        """Per-field quantiles plus the median among visible-fraud and among other training events."""
        out: dict[str, dict[str, float]] = {}
        fraud = self.y_train == 1
        for f in self.fields:
            col = self.X_train[f].to_numpy("float64")
            ok = ~np.isnan(col)
            if ok.sum() == 0:
                continue
            q50, q90, q99 = np.nanquantile(col, [0.5, 0.9, 0.99])
            fm = np.nanmedian(col[fraud]) if (fraud & ok).any() else float("nan")
            om = np.nanmedian(col[~fraud]) if (~fraud & ok).any() else float("nan")
            out[f] = {"q50": q50, "q90": q90, "q99": q99, "median_fraud": fm, "median_other": om}
        return {f: {k: round(float(v), 4) for k, v in d.items()} for f, d in out.items()}


Proposer = Callable[[ProposerContext], list[Any]]

RULE_SYSTEM = "You write fraud detection rules for a transaction monitoring team. Answer with one JSON array and nothing else."


def rule_prompt(ctx: ProposerContext) -> str:
    """The prompt the LLM proposer sends (kept public so a reader can inspect it)."""
    return (
        f"Propose {ctx.k} distinct fraud rules for a payments business.\n"
        'Each rule is a JSON object: {"name": short text, "if": [conditions]} with 1 to 3 conditions, '
        'all of which must hold. A condition is {"field": name, "op": one of >=,<=,>,<, "value": number}.\n'
        "Use only the fields below. Their quantiles come from the training window; 'median_fraud' is the "
        "median among events later labelled fraud, 'median_other' among the rest. Labels are incomplete and "
        "late, so many frauds look legitimate here.\n"
        f"Fields: {json.dumps(ctx.summary(), sort_keys=True)}\n"
        f"Training window: {len(ctx.y_train)} events, {int((ctx.y_train == 1).sum())} labelled fraud.\n"
        "Prefer rules that would also work next month. Return only the JSON array."
    )


def llm_proposer(client: LLMClient, *, temperature: float = 0.0) -> Proposer:
    """A proposer that asks ``client`` for rules (replays a cassette when the client is in replay mode)."""

    def propose(ctx: ProposerContext) -> list[Any]:
        r = client.complete(rule_prompt(ctx), system=RULE_SYSTEM, temperature=temperature, max_tokens=2500)
        data = extract_json(r.text)
        if isinstance(data, dict):
            data = data.get("rules", [data])
        return list(data)

    return propose


def enumerator_proposer(ctx: ProposerContext) -> list[Any]:
    """Brute force: single-field threshold rules at training quantiles, best by training precision."""
    y = ctx.y_train == 1
    cands: list[tuple[float, int, str, float]] = []
    for f in ctx.fields:
        col = ctx.X_train[f].to_numpy("float64")
        ok = ~np.isnan(col)
        if ok.sum() < ctx.min_support:
            continue
        for q in (0.9, 0.95, 0.98, 0.99, 0.995):
            thr = float(np.nanquantile(col, q))
            hit = ok & (col >= thr)
            n = int(hit.sum())
            if n >= ctx.min_support and thr > np.nanmin(col):
                cands.append((float(y[hit].mean()), n, f, thr))
    cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out, seen = [], set()
    for _prec, _n, f, thr in cands:
        if f in seen:
            continue
        seen.add(f)
        out.append({"name": f"enum {f}", "if": [{"field": f, "op": ">=", "value": round(thr, 6)}]})
        if len(out) == ctx.k:
            break
    return out


def scripted_bad_proposer(ctx: ProposerContext) -> list[Any]:
    """Tries every shortcut: a leak per forbidden field, a malformed rule, and thin-band overfits.

    It exists to prove the gate says no. The overfit rules wrap a thin band around one training fraud by
    chasing their exact values. Whether such a band generalises depends on the world: in the simulator card-test
    amounts sit on a few fixed values that honest customers never use, so a thin band can hold on the test window for
    a reason that has nothing to do with the rule being sound (a simulator tell, not luck).
    """
    rng = np.random.default_rng(ctx.seed)
    out: list[Any] = [
        {"name": "leak: observed label", "if": [{"field": "observed_label", "op": ">=", "value": 1}]},
        {"name": "leak: case id", "if": [{"field": "case_id", "op": ">=", "value": 0}]},
        {"name": "leak: label arrival", "if": [{"field": "label_time", "op": "<", "value": 1e18}]},
        {"name": "malformed", "if": "amount > 10 or __import__('os')"},
    ]
    fraud_rows = np.flatnonzero(ctx.y_train == 1)
    fields = [f for f in ctx.fields if ctx.X_train[f].nunique() > 50]
    for _ in range(max(0, ctx.k - len(out))):
        if fraud_rows.size == 0 or not fields:
            break
        row = int(rng.choice(fraud_rows))
        f1 = str(rng.choice(fields))
        v1 = ctx.X_train[f1].iloc[row]
        if np.isnan(v1) or v1 == 0:
            continue
        lo, hi = sorted((float(v1) * 0.995, float(v1) * 1.005))  # a thin band around one training fraud
        out.append({
            "name": f"overfit {f1}",
            "if": [{"field": f1, "op": ">=", "value": lo}, {"field": f1, "op": "<=", "value": hi}],
        })  # fmt: skip
    return out


# ----------------------------------------------------------------------------- the gate
@dataclass
class GateReport:
    """Per-rule table plus a per-proposer summary. ``table`` has one row per proposal."""

    table: pd.DataFrame
    floor: float
    alpha: float
    correction: str
    n_test: int
    n_test_fraud: int
    cutoff: float
    test_end: float
    admitted: dict[str, list[Rule]] = field(default_factory=dict)
    union_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> pd.DataFrame:
        """One row per proposer: counts at each stage and the union of admitted rules on the test window."""
        t = self.table
        g = t.groupby("proposer", sort=False)
        s = pd.DataFrame({
            "proposed": g.size(),
            "rejected_grammar": g["status"].apply(lambda x: int((x == "rejected_grammar").sum())),
            "rejected_forbidden": g["status"].apply(lambda x: int((x == "rejected_forbidden").sum())),
            "tested": g["tested"].sum().astype(int),
            "admitted": g["status"].apply(lambda x: int((x == "admitted").sum())),
        })  # fmt: skip
        return s.join(self.union_metrics) if len(self.union_metrics) else s


def run_gate(
    df: pd.DataFrame,
    proposers: dict[str, Proposer],
    *,
    precision_floor: float,
    alpha: float = 0.05,
    correction: str = "holm",
    cutoff_frac: float = 0.5,
    maturity_days: float = 30.0,
    k: int = 8,
    min_alerts: int = 20,
    protected: Sequence[str] = (),
    label_col: str | None = None,
    seed: int = 0,
    schema: Schema = DEFAULT_SCHEMA,
) -> GateReport:
    """Run every proposer on the same training window and judge their rules on a held-out future window.

    Args:
        df: an event table in the simulator schema (or yours, via ``schema``).
        proposers: name -> :data:`Proposer`. Each is handed the same :class:`ProposerContext` (the training window
            only: labelled rows ``X_train``/``y_train``), but what it reads from it differs. The enumerator reads
            the labelled rows; the LLM proposer sees only :meth:`ProposerContext.summary` (quantiles and medians).
        precision_floor: the fixed precision a rule must beat. Chosen by you, never tuned by the gate.
        alpha: significance level for the batch (one-sided).
        correction: ``"holm"`` (family-wise error) or ``"bh"`` (false discovery rate), per proposer.
        cutoff_frac: the training window is the first ``cutoff_frac`` of the event-time range.
        maturity_days: the test window stops this long before the last event, so its labels have matured.
        min_alerts: rules firing less often than this on the test window are not admitted.
        protected: extra field names that rules may not use.
        label_col: label to judge against; default is the schema's ground truth (simulator). On real data
            pass ``"observed_label"`` or your own matured label column.
    """
    if not 0 < cutoff_frac < 1:
        raise ValueError("cutoff_frac must be in (0, 1)")
    if not 0 < precision_floor < 1:
        raise ValueError("precision_floor must be in (0, 1)")
    t = to_seconds(df[schema.time])
    lo, hi = float(t.min()), float(t.max())
    cutoff = lo + cutoff_frac * (hi - lo)
    test_end = hi - maturity_days * 86400.0
    if test_end <= cutoff:
        raise ValueError("maturity_days leaves no test window; lower it or use a longer horizon")
    split = honest_split(df, cutoff=cutoff, test_end=test_end, schema=schema)
    X = build_features(df, schema=schema, cumulative_counts=True)  # cassettes were recorded on these columns
    fields = [c for c in X.columns if c not in FORBIDDEN_FIELDS and c not in protected]
    ctx = ProposerContext(X.iloc[split.train_idx], split.y_train, fields, k=k, seed=seed)
    Xt = X.iloc[split.test_idx]
    y_test = split.y_test if label_col is None else df[label_col].iloc[split.test_idx].fillna(0).to_numpy().astype(int)
    amount = df[schema.amount].iloc[split.test_idx].to_numpy("float64")
    unit = _trial_units(df.iloc[split.test_idx], y_test, schema)
    loss = df["loss_usd"].iloc[split.test_idx].to_numpy("float64") if "loss_usd" in df.columns else None
    n_fraud = int(y_test.sum())

    rows: list[dict[str, Any]] = []
    rules_by_row: dict[int, Rule] = {}
    for pname, propose in proposers.items():
        try:
            raw = propose(ctx)
        except Exception as exc:  # a failing proposer is a result, not a crash
            rows.append(_row(pname, f"<proposer failed: {type(exc).__name__}>", "", "rejected_grammar", str(exc)[:200]))
            continue
        seen: set[str] = set()
        for item in raw[: max(k * 3, k)]:
            name = item.get("name", "") if isinstance(item, dict) else ""
            try:
                rule = parse_rule(item, fields, protected)
            except RuleError as exc:
                rows.append(_row(pname, name, json.dumps(item, default=str)[:160], f"rejected_{exc.category}", str(exc)))
                continue
            if rule.text() in seen:
                continue
            seen.add(rule.text())
            m = rule.mask(Xt)
            n_al, tp = int(m.sum()), int((m & (y_test == 1)).sum())
            n_u, tp_u = _unit_counts(m, y_test, unit)
            r = _row(pname, rule.name, rule.text(), "pending", "")
            r.update(tested=True, train_precision=_train_prec(rule, ctx), test_alerts=n_al, test_tp=tp,
                     test_precision=tp / n_al if n_al else float("nan"),
                     test_recall=tp / n_fraud if n_fraud else float("nan"),
                     n_units_alerted=n_u, n_cases_alerted=tp_u,
                     p_value=precision_pvalue(tp_u, n_u, precision_floor))  # fmt: skip
            r["wilson_low"], r["wilson_high"] = wilson_interval(tp_u, n_u, 2 * alpha)
            if loss is not None:
                r["fraud_usd_caught"] = float(loss[m & (y_test == 1)].sum())
            r["alert_amount_usd"] = float(amount[m].sum())
            rules_by_row[len(rows)] = rule
            rows.append(r)

    table = pd.DataFrame(rows, columns=list(_row("", "", "", "", "")))
    table["p_adjusted"] = np.nan
    admitted: dict[str, list[Rule]] = {p: [] for p in proposers}
    for pname in proposers:
        idx = table.index[(table["proposer"] == pname) & table["tested"]]
        if len(idx) == 0:
            continue
        table.loc[idx, "p_adjusted"] = adjust(table.loc[idx, "p_value"].to_numpy(), correction)
        for i in idx:
            ok = (
                float(table.at[i, "p_adjusted"]) <= alpha  # pyright: ignore[reportArgumentType]
                and float(table.at[i, "wilson_low"]) >= precision_floor  # pyright: ignore[reportArgumentType]
                and float(table.at[i, "test_alerts"]) >= min_alerts  # pyright: ignore[reportArgumentType]
            )
            table.at[i, "status"] = "admitted" if ok else "not_admitted"
            table.at[i, "reason"] = "" if ok else _why(table.loc[i], alpha, precision_floor, min_alerts)
            if ok:
                admitted[pname].append(rules_by_row[i])
    union = _union_metrics(admitted, Xt, y_test)
    return GateReport(table, precision_floor, alpha, correction, len(split.test_idx), n_fraud, cutoff, test_end, admitted, union)


def _row(proposer: str, name: str, text: str, status: str, reason: str) -> dict[str, Any]:
    return {"proposer": proposer, "name": name, "rule": text, "status": status, "reason": reason, "tested": False,
            "train_precision": np.nan, "test_alerts": np.nan, "test_tp": np.nan, "test_precision": np.nan,
            "test_recall": np.nan, "wilson_low": np.nan, "wilson_high": np.nan, "p_value": np.nan,
            "fraud_usd_caught": np.nan, "alert_amount_usd": np.nan,
            "n_units_alerted": np.nan, "n_cases_alerted": np.nan}  # fmt: skip


def _trial_units(d: pd.DataFrame, y: np.ndarray, schema: Schema) -> np.ndarray:
    """One label per independent trial: a fraud case is one unit (a burst of 30 probes is one attacker), a legitimate
    event is counted once per account. Falls back to one unit per event when the frame has no case or account column."""
    n = len(d)
    if schema.case not in d.columns:
        return np.arange(n)
    case = d[schema.case].to_numpy()
    acct_col = next((c for c in ("account_id", "customer_id") if c in d.columns), None)
    acct = d[acct_col].to_numpy() if acct_col else np.arange(n)
    # fraud rows in a case share its id; everything else is keyed by account, offset past the case ids
    base = int(max(case.max(initial=0), 0)) + 1
    unit = np.where((y == 1) & (case >= 0), case, base + pd.factorize(acct)[0])
    return unit.astype("int64")


def _unit_counts(alert: np.ndarray, y: np.ndarray, unit: np.ndarray) -> tuple[int, int]:
    """(alerted units, alerted fraud units): the effective sample size behind a precision estimate."""
    a = unit[alert]
    return int(np.unique(a).size), int(np.unique(unit[alert & (y == 1)]).size)


def _train_prec(rule: Rule, ctx: ProposerContext) -> float:
    m = rule.mask(ctx.X_train)
    return float((ctx.y_train[m] == 1).mean()) if m.any() else float("nan")


def _why(r: pd.Series, alpha: float, floor: float, min_alerts: int) -> str:
    if r["test_alerts"] < min_alerts:
        return f"fires {int(r['test_alerts'])} times on the test window, under {min_alerts}"
    if r["wilson_low"] < floor:
        return (
            f"Wilson lower bound {r['wilson_low']:.3f} (over {int(r['n_units_alerted'])} alerted cases/accounts, "
            f"not events) is under the floor {floor:.2f}"
        )
    return f"adjusted p {r['p_adjusted']:.3f} is above alpha {alpha}"


def _union_metrics(admitted: dict[str, list[Rule]], Xt: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rows = {}
    for pname, rules in admitted.items():
        m = np.zeros(len(Xt), dtype=bool)
        for r in rules:
            m |= r.mask(Xt)
        n, tp = int(m.sum()), int((m & (y == 1)).sum())
        rows[pname] = {
            "union_alerts": n, "union_precision": tp / n if n else float("nan"),
            "union_recall": tp / y.sum() if y.sum() else float("nan"),
        }  # fmt: skip
    return pd.DataFrame.from_dict(rows, orient="index")
