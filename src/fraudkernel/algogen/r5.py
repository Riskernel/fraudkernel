"""Recipe R5 (class (a), held until the specification check): a case summary where every fact must be in the evidence.

A language model drafts a short investigator summary of a flagged case. Each sentence must cite the evidence
rows it relies on. Deterministic code then reads every number, date, time and entity id in each sentence. It
keeps the sentence only if every one of those strings appears in the rows that sentence cites. A sentence that
fails is dropped from the published summary and listed, with the reason, in an audit table. The code never
rewrites a sentence and never asks the model a second time.

What the check does not do: it does not confirm that a sentence *uses* the strings correctly, it does not read
words (merchant categories, rails, event types), and it does not read number words ("seven") or relative times
("two hours later"). The tests pin those gaps on purpose.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.eval.metrics import alert_mask

from .llm import LLMClient

R5_SYSTEM = (
    "You write short case summaries for fraud investigators working on a synthetic payments dataset. "
    "Use only facts that appear in the evidence table you are given. Answer in plain prose."
)
R5_MAX_TOKENS = 6000  # the answer budget also covers the model's own thinking

EVIDENCE_COLUMNS: tuple[str, ...] = (
    "event_id", "event_time", "account_id", "device_id", "ip_id", "counterparty_id",
    "event_type", "rail", "amount", "category", "geo_km", "session_sec", "legacy_score",
)  # fmt: skip
# Ground truth and information that arrived later: never shown to the model.
WITHHELD_COLUMNS: tuple[str, ...] = (
    "is_fraud", "typology", "case_id", "hop", "loss_usd", "friendly_fraud", "observed_label",
    "label_time", "label_source", "reviewed", "review_time", "referrer_id",
)  # fmt: skip
ENTITY_PREFIX = {"event_id": "evt", "account_id": "acct", "device_id": "dev", "ip_id": "ip", "counterparty_id": "cp"}
_HEADER = {
    "event_id": "event", "event_time": "time", "account_id": "account", "device_id": "device", "ip_id": "ip",
    "counterparty_id": "merchant", "event_type": "type", "rail": "rail", "amount": "amount", "category": "category",
    "geo_km": "geo_km", "session_sec": "session_sec", "legacy_score": "alert_score",
}  # fmt: skip

REASON_NO_CITATION = "no citation"
REASON_UNKNOWN_ROW = "cites a row that does not exist"
REASON_UNREADABLE = "a number or date the checker cannot read"
REASON_NOT_IN_ROWS = "not in the cited rows"
REASONS = (REASON_NO_CITATION, REASON_UNKNOWN_ROW, REASON_UNREADABLE, REASON_NOT_IN_ROWS)


@dataclass(frozen=True)
class R5Config:
    n_cases: int = 3  # accounts narrated
    max_rows: int = 12  # event rows per case (E1..E12), plus the summary row E0
    alert_share: float = 0.01  # an account is "flagged" if one of its events is in the top 1% of the alert score
    score_column: str = "legacy_score"


@dataclass(frozen=True)
class Evidence:
    case_key: str  # e.g. "acct:13"
    table: pd.DataFrame  # rendered strings; index "E0", "E1", ...
    row_tokens: dict[str, frozenset[str]]  # row id -> normalized tokens (same tokenizer as sentences)
    header: str = ""
    lines: tuple[str, ...] = ()  # the rendered pipe-table lines, E0 first

    def table_text(self) -> str:
        """The pipe table the model sees: a header line, then E0, then E1 onward."""
        return "\n".join([self.header, *self.lines])


@dataclass(frozen=True)
class SentenceCheck:
    index: int
    sentence: str
    cited: tuple[str, ...]
    tokens: tuple[str, ...]
    kept: bool
    reason: str  # "" when kept; else one of REASONS
    offending: tuple[str, ...]
    found_in_uncited: tuple[str, ...]  # diagnostic only: uncited rows that hold an offending token


@dataclass
class NarrativeCheck:
    case_key: str
    narrator: str
    raw_text: str
    sentences: list[SentenceCheck]
    published: str  # kept sentences, in order, citations kept

    @property
    def n_kept(self) -> int:
        return sum(s.kept for s in self.sentences)

    @property
    def n_rejected(self) -> int:
        return len(self.sentences) - self.n_kept


@dataclass
class R5Report:
    cases: list[str]
    evidence: dict[str, Evidence]
    checks: dict[tuple[str, str], NarrativeCheck]  # (narrator, case_key)
    summary: pd.DataFrame
    audit: pd.DataFrame


Narrator = Callable[[Evidence], str]


# ---------------------------------------------------------------------------------------------- text reading
_DASHES = dict.fromkeys(list(range(0x2010, 0x2016)) + [0x2212], "-")
_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"
)
_ENTITY = re.compile(r"\b(acct|dev|ip|cp|evt):(\d+)\b", re.I)
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_TIME = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)(?::[0-5]\d(?:\.\d+)?)?\b")
_OTHER_DATES = (
    re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b", re.I),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b", re.I),
    re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"),
)
_NUMBER = re.compile(r"(?<![\w.])-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w.]\d)(?![A-Za-z_])")
_CITE = re.compile(r"\[\s*(E\d+(?:\s*[,;]\s*E\d+)*)\s*\]")
_CITE_ONLY = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+[.]?\s*$")
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\"(])")


def normalize(text: str) -> str:
    """NFKC, one dash, one space, no Markdown emphasis. Applied to sentences and to rendered rows alike."""
    t = unicodedata.normalize("NFKC", text).translate(_DASHES)
    t = re.sub(r"[^\S\n]", " ", t)  # every kind of space (NBSP included) becomes one plain space; newlines stay
    for mark in ("**", "__", "*", "`"):
        t = t.replace(mark, "")
    return t


def split_sentences(text: str) -> list[str]:
    """Split a draft into sentences (see the module docstring); a citation-only fragment joins the previous one."""
    out: list[str] = []
    for line in normalize(text).split("\n"):
        line = _LIST_MARKER.sub("", line).strip()
        if not line:
            continue
        for frag in _SPLIT.split(line):
            frag = frag.strip()
            if not frag:
                continue
            if out and _CITE_ONLY.match(frag):
                out[-1] = f"{out[-1]} {frag}"
            else:
                out.append(frag)
    return out


def extract_citations(sentence: str) -> tuple[tuple[str, ...], str]:
    """Cited row ids (in order, no repeats) and the sentence with its citations removed."""
    cited: list[str] = []
    for m in _CITE.finditer(sentence):
        for part in re.split(r"[,;]", m.group(1)):
            p = part.strip()
            if p and p not in cited:
                cited.append(p)
    return tuple(cited), _CITE.sub(" ", sentence)


def _number_token(raw: str) -> str:
    s = raw.replace("$", "").replace(",", "").replace("%", "")
    try:
        d = Decimal(s)
    except InvalidOperation:
        return "bad:number"
    if d == 0:
        return "num:0"
    return "num:" + format(d.normalize(), "f")


def tokenize(text: str) -> list[str]:
    """Every entity id, date, time and number in ``text`` as a normalized token, in rule order (see module docs)."""
    t = normalize(text).replace("\n", " ")
    tokens: list[str] = []

    def take(pattern: re.Pattern[str], make: Callable[[re.Match[str]], str]) -> None:
        nonlocal t

        def sub(m: re.Match[str]) -> str:
            tokens.append(make(m))
            return " "

        t = pattern.sub(sub, t)

    take(_ENTITY, lambda m: f"ent:{m.group(1).lower()}:{int(m.group(2))}")

    def iso(m: re.Match[str]) -> str:
        try:
            date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return "bad:date"
        return f"date:{m.group(1)}-{m.group(2)}-{m.group(3)}"

    take(_ISO_DATE, iso)
    take(_TIME, lambda m: f"time:{m.group(1)}:{m.group(2)}")
    for pat in _OTHER_DATES:
        take(pat, lambda m: "bad:date")
    take(_NUMBER, lambda m: _number_token(m.group(0)))
    if re.search(r"\d", t):
        tokens.append("bad:number")
    return tokens


# ---------------------------------------------------------------------------------------------- evidence
def _score_series(df: pd.DataFrame, cfg: R5Config, score: np.ndarray | None) -> pd.Series:
    if score is None:
        return df[cfg.score_column].astype("float64")
    arr = np.asarray(score, dtype="float64")
    if arr.shape != (len(df),):
        raise ValueError("score must hold one value per row of the frame")
    return pd.Series(arr, index=df.index)


def flag_cases(df: pd.DataFrame, cfg: R5Config | None = None, *, score: np.ndarray | None = None) -> list[str]:
    """Accounts that own an event in the top ``alert_share`` of the score, strongest first: ``["acct:13", ...]``."""
    cfg = cfg or R5Config()
    s = _score_series(df, cfg, score)
    mask = alert_mask(s.to_numpy(), cfg.alert_share)
    flagged = pd.DataFrame({"account_id": df["account_id"].to_numpy()[mask], "score": s.to_numpy()[mask]})
    best = flagged.groupby("account_id")["score"].max().reset_index()
    best = best.sort_values(["score", "account_id"], ascending=[False, True], kind="stable").head(cfg.n_cases)
    return [f"acct:{int(a)}" for a in best["account_id"]]


def _ent(prefix_col: str, v: Any) -> str:
    return f"{ENTITY_PREFIX[prefix_col]}:{int(v)}"


def _render_row(r: pd.Series, names: Sequence[str] | None) -> dict[str, str]:
    cells = {
        "event_id": _ent("event_id", r["event_id"]),
        "event_time": pd.Timestamp(r["event_time"]).strftime("%Y-%m-%d %H:%M"),
        "account_id": _ent("account_id", r["account_id"]),
        "device_id": _ent("device_id", r["device_id"]),
        "ip_id": _ent("ip_id", r["ip_id"]),
        "counterparty_id": _ent("counterparty_id", r["counterparty_id"]),
        "event_type": str(r["event_type"]),
        "rail": str(r["rail"]),
        "amount": f"${float(r['amount']):,.2f}",
    }
    if names is not None:
        cells["category"] = str(names[int(r["category"])])
    cells["geo_km"] = f"{float(r['geo_km']):.1f}"
    cells["session_sec"] = f"{float(r['session_sec']):.1f}"
    cells["legacy_score"] = f"{float(r['legacy_score']):.3f}"
    return cells


def build_evidence(
    df: pd.DataFrame,
    case_key: str,
    cfg: R5Config | None = None,
    *,
    score: np.ndarray | None = None,
    category_names: Sequence[str] | None = None,
) -> Evidence:
    """The evidence rows for one flagged account: a code-computed summary row E0, then up to ``max_rows`` events."""
    cfg = cfg or R5Config()
    prefix, _, num = case_key.partition(":")
    if prefix != "acct" or not num.isdigit():
        raise ValueError(f"case key must look like 'acct:13', got {case_key!r}")
    s = _score_series(df, cfg, score)
    case = df[df["account_id"] == int(num)]
    if case.empty:
        raise ValueError(f"no events for {case_key}")
    # the alert-score column shown to the model is the score the case was flagged on
    case = case.assign(legacy_score=s.loc[case.index])
    top = case.sort_values(["legacy_score", "event_id"], ascending=[False, True], kind="stable").head(cfg.max_rows)
    top = top.sort_values(["event_time", "event_id"], kind="stable")
    cols = [c for c in EVIDENCE_COLUMNS if c != "category" or category_names is not None]
    rows = [_render_row(r, category_names) for _, r in top.iterrows()]
    shown = pd.DataFrame(rows, columns=cols, index=[f"E{i}" for i in range(1, len(rows) + 1)])
    when = case["event_time"]
    summary = (
        f"case {case_key} | events {len(case)} | first {pd.Timestamp(when.min()).strftime('%Y-%m-%d %H:%M')} | "
        f"last {pd.Timestamp(when.max()).strftime('%Y-%m-%d %H:%M')} | total amount ${float(case['amount'].sum()):,.2f} | "
        f"devices {shown['device_id'].nunique()} | IP addresses {shown['ip_id'].nunique()} | "
        f"merchants {shown['counterparty_id'].nunique()} | top alert score {float(case['legacy_score'].max()):.3f}"
    )
    header = "row | " + " | ".join(_HEADER[c] for c in cols)
    lines = [f"E0 | {summary}"] + [f"{i} | " + " | ".join(shown.loc[i, cols]) for i in shown.index]
    table = pd.concat([pd.DataFrame({"summary": [summary]}, index=["E0"]), shown], axis=0).fillna("")
    row_tokens = {"E0": frozenset(tokenize(summary))}
    for i in shown.index:
        row_tokens[i] = frozenset(tokenize(" ".join(shown.loc[i, cols])))
    return Evidence(case_key, table, row_tokens, header, tuple(lines))


def narrative_prompt(ev: Evidence) -> str:
    return (
        "Below is the evidence for one flagged case from a synthetic payments dataset: a summary row (E0) and the "
        "case's events (E1 onward).\n\n"
        "Write an investigator summary of 4 to 7 sentences describing what the rows show: timing, amounts, devices, "
        "IP addresses, merchants and alert scores. Do not decide whether this is fraud and do not recommend an action.\n\n"
        "Rules:\n"
        "1. End every sentence with the rows it relies on in square brackets, for example [E2] or [E2, E5]. "
        "Do not write ranges such as [E2-E5].\n"
        "2. Copy every number, date, time and identifier exactly as it is written in the rows you cite: amounts like "
        "$1,234.50, dates as YYYY-MM-DD, times as HH:MM, identifiers like acct:13 or dev:839.\n"
        "3. Give a count or a total only if it is written in E0. Do not calculate new numbers.\n"
        "4. Write plain sentences only, with no headings, lists or tables.\n\n"
        f"Evidence:\n{ev.table_text()}"
    )


# ---------------------------------------------------------------------------------------------- the sentence check
def check_sentence(sentence: str, ev: Evidence, index: int = 0) -> SentenceCheck:
    """Keep or reject one sentence. The first failing check wins; there is no partial credit and no rewrite."""
    cited, rest = extract_citations(sentence)
    tokens = tuple(dict.fromkeys(tokenize(rest)))

    def verdict(reason: str, offending: tuple[str, ...] = (), found: tuple[str, ...] = ()) -> SentenceCheck:
        return SentenceCheck(index, sentence, cited, tokens, not reason, reason, offending, found)

    if not cited:
        return verdict(REASON_NO_CITATION)
    if any(c not in ev.row_tokens for c in cited):
        return verdict(REASON_UNKNOWN_ROW, tuple(c for c in cited if c not in ev.row_tokens))
    bad = tuple(t for t in tokens if t.startswith("bad:"))
    if bad:
        return verdict(REASON_UNREADABLE, bad)
    allowed = frozenset().union(*(ev.row_tokens[c] for c in cited))
    missing = tuple(t for t in tokens if t not in allowed)
    if missing:
        found = tuple(r for r, toks in ev.row_tokens.items() if r not in cited and toks & set(missing))
        return verdict(REASON_NOT_IN_ROWS, missing, found)
    return verdict("")


def check_narrative(text: str, ev: Evidence, narrator: str = "") -> NarrativeCheck:
    """Check every sentence of a draft. ``published`` holds the kept sentences in their original order."""
    checks = [check_sentence(s, ev, i) for i, s in enumerate(split_sentences(text))]
    published = " ".join(c.sentence for c in checks if c.kept)
    return NarrativeCheck(ev.case_key, narrator, text, checks, published)


# ---------------------------------------------------------------------------------------------- narrators
def llm_narrator(client: LLMClient, *, temperature: float = 0.0) -> Narrator:
    """A narrator that asks ``client`` (plain-text answer, no JSON)."""
    return lambda ev: (
        client.complete(narrative_prompt(ev), system=R5_SYSTEM, temperature=temperature, max_tokens=R5_MAX_TOKENS).text
    )


def _cell(ev: Evidence, row: str, col: str) -> str:
    return str(ev.table.loc[row, col])


def _event_rows(ev: Evidence) -> list[str]:
    return [i for i in ev.table.index if i != "E0"]


def template_narrator(ev: Evidence) -> str:
    """No model: four sentences written from E0 and the first and last event rows, with citations."""
    s0 = str(ev.table.loc["E0", "summary"])
    first_last = re.search(r"first (\S+ \S+) \| last (\S+ \S+) \|", s0)
    n_events = re.search(r"events (\d+)", s0)
    total = re.search(r"total amount (\$[\d,]+\.\d{2})", s0)
    dev, ips, mer = (re.search(rf"{k} (\d+)", s0) for k in ("devices", "IP addresses", "merchants"))
    top = re.search(r"top alert score (-?\d+\.\d+)", s0)
    assert first_last and n_events and total and dev and ips and mer and top
    rows = _event_rows(ev)

    def event_line(r: str, word: str) -> str:
        return (
            f"The {word} event listed, {_cell(ev, r, 'event_id')} at {_cell(ev, r, 'event_time')}, was a "
            f"{_cell(ev, r, 'amount')} {_cell(ev, r, 'event_type')} from {_cell(ev, r, 'device_id')} and "
            f"{_cell(ev, r, 'ip_id')} with an alert score of {_cell(ev, r, 'legacy_score')} [{r}]."
        )

    return " ".join(
        [
            f"The case is {ev.case_key}, with {n_events.group(1)} events between {first_last.group(1)} and "
            f"{first_last.group(2)} [E0].",
            f"Together they total {total.group(1)} across {dev.group(1)} devices, {ips.group(1)} IP addresses and "
            f"{mer.group(1)} merchants [E0].",
            event_line(rows[0], "first"),
            event_line(rows[-1], "last"),
        ]
    )


def scripted_bad_narrator(ev: Evidence) -> str:
    """Deliberately wrong, to show the check working: sentence 1 is right; each later one has one defect."""
    rows = _event_rows(ev)
    r1 = rows[0]
    amt1, when1 = _cell(ev, r1, "amount"), _cell(ev, r1, "event_time")
    day1 = datetime.strptime(when1[:10], "%Y-%m-%d")
    other = next((r for r in rows[1:] if not set(tokenize(_cell(ev, r, "amount"))) & ev.row_tokens[r1]), None)
    amt2 = _cell(ev, other, "amount") if other else "$999.98"
    max_dev = max(int(_cell(ev, r, "device_id").split(":")[1]) for r in rows)
    sentences = [
        f"The first event, {_cell(ev, r1, 'event_id')}, was a {amt1} {_cell(ev, r1, 'event_type')} at {when1} [{r1}].",
        f"A second charge of $999.99 appears in the case [{r1}].",
        f"The first event happened on {(day1 + timedelta(days=1)).strftime('%Y-%m-%d')} [{r1}].",
        f"The first event used device dev:{max_dev + 1} [{r1}].",
        f"The next event was for {amt2} [{r1}].",
        f"The first event was a {amt1} {_cell(ev, r1, 'event_type')} at {when1}.",
        f"The first event took place on {day1.strftime('%B')} {day1.day} [{r1}].",
        f"The first event was worth about 1.2k [{r1}].",
    ]
    return " ".join(sentences)


# ---------------------------------------------------------------------------------------------- the recipe
_REASON_COLUMN = {
    REASON_NO_CITATION: "no_citation",
    REASON_UNKNOWN_ROW: "unknown_row",
    REASON_UNREADABLE: "unreadable_form",
    REASON_NOT_IN_ROWS: "not_in_cited_rows",
}


def run_r5(
    df: pd.DataFrame,
    narrators: Mapping[str, Narrator],
    cfg: R5Config | None = None,
    *,
    score: np.ndarray | None = None,
    category_names: Sequence[str] | None = None,
) -> R5Report:
    """Flag cases, build their evidence, let every narrator write, check every sentence, and tabulate."""
    cfg = cfg or R5Config()
    cases = flag_cases(df, cfg, score=score)
    evidence = {c: build_evidence(df, c, cfg, score=score, category_names=category_names) for c in cases}
    checks: dict[tuple[str, str], NarrativeCheck] = {}
    srows: list[dict[str, Any]] = []
    arows: list[dict[str, Any]] = []
    for name, narrate in narrators.items():
        for case in cases:
            nc = check_narrative(narrate(evidence[case]), evidence[case], name)
            checks[(name, case)] = nc
            counts = {col: 0 for col in _REASON_COLUMN.values()}
            for s in nc.sentences:
                if s.reason:
                    counts[_REASON_COLUMN[s.reason]] += 1
                arows.append(
                    {
                        "narrator": name, "case": case, "index": s.index, "kept": s.kept, "reason": s.reason,
                        "cited": ", ".join(s.cited), "offending": ", ".join(s.offending),
                        "found_in_uncited": ", ".join(s.found_in_uncited), "sentence": s.sentence,
                    }
                )  # fmt: skip
            n = len(nc.sentences)
            srows.append(
                {
                    "narrator": name,
                    "case": case,
                    "sentences": n,
                    "kept": nc.n_kept,
                    "rejected": nc.n_rejected,
                    **counts,
                    "kept_share": nc.n_kept / n if n else 0.0,
                }  # fmt: skip
            )
    summary = pd.DataFrame(srows)
    audit = pd.DataFrame(
        arows,
        columns=["narrator", "case", "index", "kept", "reason", "cited", "offending", "found_in_uncited", "sentence"],
    )
    return R5Report(cases, evidence, checks, summary, audit)
