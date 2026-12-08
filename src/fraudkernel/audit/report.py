"""Render the audit result dict as one self-contained HTML file."""

from __future__ import annotations

import base64
import datetime as _dt
import functools
import html
import math
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

from .. import _palette
from . import svg

_ROOT_VARS = (
    "".join(f"--{k}:{v};" for k, v in _palette.PALETTE.items()) + f"--font:{_palette.FONT_BODY};--mono:{_palette.FONT_MONO};"
    "--rule:var(--grid);--card:var(--surface);--wash:color-mix(in srgb,var(--grid) 40%,var(--surface));--r:10px;--gap:1.5rem"
)

# IBM Plex (SIL OFL 1.1) is packaged in audit/fonts and embedded as base64, so the report is one file that renders
# in Plex with no network call. Latin subsets, woff2 only.
_FACES = (
    ("IBM Plex Sans", 400, "IBMPlexSans-Regular"),
    ("IBM Plex Sans", 600, "IBMPlexSans-SemiBold"),
    ("IBM Plex Sans", 700, "IBMPlexSans-Bold"),
    ("IBM Plex Mono", 600, "IBMPlexMono-SemiBold"),
)


@functools.lru_cache(maxsize=1)
def _font_faces() -> str:
    fonts = resources.files("fraudkernel.audit").joinpath("fonts")
    rules = []
    for family, weight, name in _FACES:
        data = base64.b64encode(fonts.joinpath(f"{name}.woff2").read_bytes()).decode("ascii")
        rules.append(
            f'@font-face{{font-family:"{family}";font-weight:{weight};font-style:normal;font-display:block;'
            f'src:url(data:font/woff2;base64,{data}) format("woff2")}}'
        )
    return "".join(rules)


def _pct(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{v * 100:.{digits}f}%"


def _ci(d: dict[str, Any], pct: bool = True) -> str:
    if d.get("lo") is None or d.get("hi") is None:
        return "interval unavailable"
    f = _pct if pct else (lambda x: f"{x:.3f}")
    return f"95% CI {f(d['lo'])} to {f(d['hi'])}"


def _usd(v: float | None) -> str:
    return "n/a" if v is None else f"${v:,.0f}"


def _tile(k: str, d: dict[str, Any], pct: bool = True, note: str = "") -> str:
    est = d.get("estimate")
    v = _pct(est) if pct else ("n/a" if est is None else f"{est:.3f}")
    extra = f'<div class="ci"><strong>{html.escape(note)}</strong></div>' if note else ""
    return f'<div class="tile"><div class="k">{html.escape(k)}</div><div class="v">{v}</div><div class="ci">{_ci(d, pct)}</div>{extra}</div>'


def _labelled_only_note(s: dict[str, Any], key: str) -> str:
    """The flag beside a headline number computed on the labelled rows of a mostly unlabelled file, else an empty string."""
    if key in (s.get("labelled_only") or []):
        return f"on the labelled {s['labelled_share']:.1%} only (selected sample)"
    return ""


def _tile_not_meaningful(k: str) -> str:
    return (
        f'<div class="tile"><div class="k">{html.escape(k)}</div><div class="v muted">n/m</div>'
        '<div class="ci">not meaningful: rerun with --unlabelled negative</div></div>'
    )


def _gap_section(r: dict[str, Any]) -> str:
    g = r["split_gap"]
    rnd, lat = g["random"], g["latest"]
    rv, lv = rnd.get("estimate"), lat.get("estimate")
    rows = ""
    for name, d, colour in (("Random sample of the period", rnd, svg.BLUE), ("Latest period", lat, svg.RED)):
        v = d.get("estimate") or 0.0
        rows += (
            f'<div class="row"><span>{name}</span><div class="bar"><i style="width:{max(0.0, min(1.0, v)) * 100:.1f}%;'
            f'background:{colour}"></i></div><strong>{_pct(d.get("estimate"))}</strong></div>'
        )
    gv = g.get("gap")
    if gv is None or rv is None or lv is None:
        call = '<div class="callout">Not enough fraud in one of the two test sets to compare them.</div>'
    elif gv > 0.05:
        call = (
            f'<div class="callout"><strong>The latest period scores {_pct(gv)} points of recall below the period as a whole.</strong> '
            f"These are the same fixed scores; nothing was retrained. The difference is drift (fraud mix, prevalence or score decay) "
            f"in the latest {g['test_frac']:.0%} of events. Quote the latest-period number, and check the intervals.</div>"
        )
    elif gv < -0.05:
        call = (
            f'<div class="callout ok">The latest period scores <strong>{_pct(-gv)} points higher</strong> than a random sample of the period. '
            f"These are the same fixed scores, so this is drift, not leakage. Check the intervals: with little fraud this can be noise.</div>"
        )
    else:
        call = (
            f'<div class="callout ok">The two views agree within {_pct(abs(gv))} points: no period-to-period drift showed up in this file. '
            f"This does not test whether the model that produced the scores saw the future.</div>"
        )
    wins = r["windows"]
    chart = svg.line_chart(
        [("Recall by window", [w["start_day"] for w in wins], [w["recall"] for w in wins], svg.TEAL)],
        x_label="Days since first event (start of each window)", y_label=f"Recall at top {g['budget']:.1%}", y_max=1.0,
        title="Recall by time window",
    )  # fmt: skip
    return (
        '<section id="split"><h2>1. Whole period versus latest period (stability)</h2>'
        f'<p class="why">The same fixed scores, the same alert budget ({g["budget"]:.1%} of events), graded on a random sample of the period and on its latest part. '
        "Nothing is retrained, so this measures drift over time, not split leakage. Recall is the share of fraud that lands in the queue.</p>"
        f'<div class="gap">{rows}</div>{call}'
        f'<p class="small muted">Random sample: {_ci(rnd)}. Latest: {_ci(lat)}. Intervals resample whole days.</p>{chart}</section>'
    )


_NOT_MEANINGFUL = "Not meaningful: most rows have no label, so this is computed on a selected sample. Rerun with <code>--unlabelled negative</code>."


def _queue_section(r: dict[str, Any]) -> str:
    d = r["daily_queue"]
    rec = d["recall"]
    if d.get("not_meaningful"):
        return (
            '<section id="queue"><h2>2. Recall at a daily analyst queue</h2>'
            f'<p class="why">Analysts review {d["per_day"]:,} events a day, the highest scores of each day.</p>'
            f'<p class="muted"><strong>{_NOT_MEANINGFUL}</strong></p></section>'
        )
    return (
        '<section id="queue"><h2>2. Recall at a daily analyst queue</h2>'
        f'<p class="why">Analysts review {d["per_day"]:,} events a day, the highest scores of each day. Over {d["days"]} days that is '
        f"{d['alerts']:,} reviews and {d['caught']:,} frauds caught.</p>"
        f'<p><strong style="font-size:1.6rem">{_pct(rec.get("estimate"))}</strong> of fraud caught '
        f'<span class="muted">({_ci(rec)}, resampling whole days)</span></p></section>'
    )


def _maturity_section(r: dict[str, Any]) -> str:
    m = r["maturity"]
    if not m:
        return '<section id="maturity"><h2>3. Label maturity</h2><p class="muted">No label-time column was given, so this section is omitted. Pass --label-time.</p></section>'
    ages = m["curve"]["age_days"]
    chart = svg.line_chart(
        [("Share of fraud labelled", ages, m["curve"]["share_labeled"], svg.BLUE),
         ("Measured recall", ages, m["recall"]["recall"], svg.TEAL)],
        x_label="Days after the event", y_label="Share", y_max=1.0, title="Label maturity curve",
    )  # fmt: skip
    rows = "".join(
        f"<tr><td>{a:g} {'day' if a == 1 else 'days'}</td><td>{_pct(s)}</td><td>{_pct(rc)}</td><td>{n:,}</td></tr>"
        for a, s, rc, n in zip(ages, m["curve"]["share_labeled"], m["recall"]["recall"], m["recall"]["fraud_seen"], strict=True)
    )
    return (
        '<section id="maturity"><h2>3. Label maturity</h2>'
        '<p class="why">Fraud labels arrive late. If you grade the queue early, the fraud you have not yet been told about counts as legitimate, '
        "and the measured recall moves with the age of the answer key. Early labels often come from reviewed alerts, which are the events the score already ranked high; "
        "so measured recall can fall as labels mature and the fraud nobody reviewed is finally counted.</p>"
        f"{chart}<table><tr><th>Graded after</th><th>Fraud labelled</th><th>Measured recall</th><th>Fraud seen</th></tr>{rows}</table></section>"
    )


def _dollar_section(r: dict[str, Any]) -> str:
    d = r["dollars"]
    if not d:
        return '<section id="dollars"><h2>4. Dollar recall</h2><p class="muted">No amount column was given, so this section is omitted. Pass --amount.</p></section>'
    dr = r["headline"]["dollar_recall"]
    diff = (d["dollar_recall"] or 0) - (d["count_recall"] or 0)
    word = "more" if diff >= 0 else "fewer"
    flag = _labelled_only_note(r["summary"], "dollar_recall")
    flag_html = f'<p class="muted"><strong>{html.escape(flag)}.</strong></p>' if flag else ""
    return (
        '<section id="dollars"><h2>4. Dollar recall</h2>'
        '<p class="why">Counting frauds treats a $5 fraud and a $5,000 fraud the same. Dollar recall weighs each by its amount.</p>'
        f'<p><strong style="font-size:1.6rem">{_pct(dr.get("estimate"))}</strong> of fraud dollars caught '
        f'<span class="muted">({_ci(dr)})</span></p>{flag_html}'
        f"<p>{_usd(d['caught_dollars'])} of {_usd(d['fraud_dollars'])} in the queue at the top {r['summary']['budget']:.1%}. "
        f"Against count recall of {_pct(d['count_recall'])}, the queue catches {_pct(abs(diff))} points {word} by value than by number. "
        "Count and dollar recall here pool the top share of the whole period; the daily-queue number in section 2 takes the top N of each day, so the two differ.</p></section>"
    )


def _near_best(t: dict[str, Any]) -> tuple[list[float], list[float]]:
    """The part of the net-benefit curve worth drawing: the capacity search, ``1..max_alerts``.

    The stored curve runs further out so the unconstrained optimum is on it, but the threshold is searched only up to
    analyst capacity, and a chart that runs to ten times that shows a region the team cannot work. With fewer than
    three points inside capacity the whole curve is drawn.
    """
    xs, ys = list(t["curve"]["alerts"]), list(t["curve"]["net_benefit"])
    cap = t.get("max_alerts")
    if cap:
        keep = [i for i, x in enumerate(xs) if x <= cap]
        if len(keep) >= 3:
            return [xs[i] for i in keep], [ys[i] for i in keep]
    return xs, ys


def _threshold_section(r: dict[str, Any]) -> str:
    t = r["threshold"]
    if not t and "threshold" in (r["summary"].get("not_meaningful") or []):
        return (
            '<section id="threshold"><h2>5. Cost-optimal threshold</h2>'
            f'<p class="muted"><strong>{_NOT_MEANINGFUL}</strong> No threshold is shown: on a selected sample it can alert on '
            "half the book.</p></section>"
        )
    if not t:
        return ""
    xs, ys = _near_best(t)
    clipped = len(xs) < len(t["curve"]["alerts"])
    chart = svg.line_chart(
        [("Net benefit", xs, ys, svg.TEAL)],
        x_label="Alerts raised (highest scores first), up to analyst capacity" if clipped else "Alerts raised (highest scores first)",
        y_label="Net benefit, USD", pct=False,
        marker_x=t["alerts"] if t["alerts"] else None, title="Net benefit by alert count",
    )  # fmt: skip
    if not t["alerts"]:
        head = '<div class="callout">At these costs, no threshold pays for itself: every alert costs more than the fraud it stops.</div>'
    else:
        head = (
            f'<div class="callout ok"><strong>Alert on score at or above {t["threshold"]:.4g}</strong>: {t["alerts"]:,} alerts '
            f"({t['alert_share']:.2%} of events), net benefit {_usd(t['net_benefit'])} "
            f"({_usd(t['loss_prevented'])} stopped, {_usd(t['review_cost'])} review, {_usd(t['friction_cost'])} friction). "
            f"The search is limited to analyst capacity: {t['capacity_per_day']:,} alerts a day, {t['max_alerts']:,} over the file.</div>"
        )
        u = t.get("unconstrained") or {}
        if t.get("at_capacity"):
            head += (
                f'<p class="small muted">No interior optimum within capacity: benefit was still rising at the largest queue allowed. '
                f"With no capacity limit the best would be {u.get('alerts', 0):,} alerts ({u.get('alert_share', 0):.2%} of events, "
                f"net benefit {_usd(u.get('net_benefit'))}); that queue is larger than your analysts can work.</p>"
            )
        elif u and u.get("alerts") and u["alerts"] != t["alerts"]:
            head += f'<p class="small muted">With no capacity limit the best would be {u["alerts"]:,} alerts, net benefit {_usd(u.get("net_benefit"))}.</p>'
    return (
        '<section id="threshold"><h2>5. Cost-optimal threshold</h2>'
        f'<p class="why">With review cost ${t["review_cost_usd"]:,.2f} per alert, friction ${t["friction_cost_usd"]:,.2f} per false alert and '
        f"{t['loss_rate']:.0%} of an alerted fraud's amount stopped (100% assumes every alerted fraud is blocked before the money leaves; use a lower share for post-event review). These costs are illustrative defaults from the cost model: replace them with yours "
        "(--review-cost, --friction-cost, --loss-rate) before acting on the threshold.</p>"
        f"{head}{chart}</section>"
    )


def _cal_verdict(tab: dict[str, Any]) -> str:
    """One computed sentence: how far the top bin's mean score is from its observed fraud rate."""
    ms, fr = tab["mean_score"][-1], tab["fraud_rate"][-1]
    if not fr or not ms:
        return '<p class="small muted">The top bin has no observed fraud or a zero score, so no ratio can be quoted.</p>'
    ratio = ms / fr
    if ratio > 1.5:
        v = f"scores overstate risk about {ratio:.1f}x in the top bin"
    elif ratio < 1 / 1.5:
        v = f"scores understate risk about {1 / ratio:.1f}x in the top bin"
    else:
        v = "the top bin is within a factor of 1.5 of the observed rate"
    return f'<p class="callout">Calibration verdict: {v} (mean score {ms:.3f}, observed fraud rate {fr:.3f}).</p>'


def _provenance(r: dict[str, Any]) -> str:
    p = r.get("provenance") or {}
    if not p:
        return ""
    keys = (
        "fraudkernel_version",
        "git_sha",
        "git_dirty",
        "input_sha256",
        "input_rows",
        "columns",
        "options",
        "seed",
        "generated_utc",
    )
    rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(p.get(k)))}</td></tr>" for k in keys if k in p)
    return f'<section id="provenance"><h2>Provenance</h2><p class="why">What produced this report, so it can be tied to an input and a code version.</p><table>{rows}</table></section>'


def _calibration_section(r: dict[str, Any]) -> str:
    c = r["calibration"]
    if not c:
        return ""
    tab = c["table"]
    chart = svg.line_chart(
        [("Observed fraud rate", tab["mean_score"], tab["fraud_rate"], svg.TEAL),
         ("Perfect calibration", [0, max(tab["mean_score"] + [0.01])], [0, max(tab["mean_score"] + [0.01])], svg.MUTED)],
        x_label="Mean score in bin", y_label="Observed fraud rate", title="Reliability curve",
        y_max=1.1 * max([*tab["fraud_rate"], *tab["mean_score"], 0.01]),
    )  # fmt: skip
    return (
        '<section id="calibration"><h2>6. Calibration</h2>'
        '<p class="why">If the score is a probability, 2% scores should be fraud about 2% of the time. Ten equal-count bins, lowest to highest score.</p>'
        f"<p>Brier score <strong>{c['brier']:.5f}</strong> (predicting the base rate for everyone: {c['brier_baseline']:.5f}); "
        f"expected calibration error <strong>{c['ece']:.4f}</strong>.</p>{_cal_verdict(tab)}{chart}</section>"
    )


def _fmt_thr(v: float | None) -> str:
    return "off" if v is None or not math.isfinite(v) else f"{v:.4g}"


def _drift_section(r: dict[str, Any]) -> str:
    d = r.get("drift")
    if not d:
        return ""
    status = d["status"]
    cls = "callout ok" if status == "stable" else ("callout warn" if status == "significant" else "callout")
    bins = d.get("bins") or []
    labels = [f"B{b['bin'] + 1}" for b in bins]
    chart = svg.grouped_bar_chart(
        labels,
        [b["ref_share"] for b in bins],
        [b["cur_share"] for b in bins],
        name_a="Early period",
        name_b="Latest period",
        y_label="Share of events",
        title="Score distribution shift by quantile bin",
    )
    return (
        '<section id="drift"><h2>7. Score drift (PSI and KS)</h2>'
        '<p class="why">Score distribution shift between the earlier period and the latest period, measured across reference quantile bins. '
        "PSI below 0.10 is stable, 0.10 to 0.25 is moderate shift, and 0.25 or above signals significant score drift.</p>"
        f'<div class="{cls}"><strong>Score shift: {html.escape(status)}</strong> &mdash; '
        f"PSI <strong>{d['psi']:.4f}</strong>, KS statistic <strong>{d['ks_stat']:.4f}</strong> "
        f"(p = {d['ks_p_value']:.4g}; {d['n_ref']:,} early vs {d['n_cur']:,} latest events).</div>{chart}</section>"
    )


def _conformal_section(r: dict[str, Any]) -> str:
    cp = r.get("conformal_policy")
    if not cp:
        return ""
    th = cp["thresholds"]
    cnt = cp["latest_counts"]
    fpr = cp["latest_fpr"]
    rec = cp["latest_recall"]
    rows = (
        f"<tr><td>decline</td><td>{_fmt_thr(th['decline'])}</td><td>&le; {_pct(cp['alpha_decline'], 2)}</td>"
        f"<td>{_pct(fpr.get('decline'), 2)}</td><td>{_pct(rec.get('decline'))}</td><td>{cnt['decline']:,}</td></tr>"
        f"<tr><td>review</td><td>{_fmt_thr(th['review'])}</td><td>&le; {_pct(cp['alpha_review'], 2)}</td>"
        f"<td>{_pct(fpr.get('review_or_decline'), 2)}</td><td>{_pct(rec.get('review_or_decline'))}</td><td>{cnt['review']:,}</td></tr>"
        f"<tr><td>step_up</td><td>{_fmt_thr(th['step_up'])}</td><td>&le; {_pct(cp['alpha_step_up'], 2)}</td>"
        f"<td>{_pct(fpr.get('any_intervention'), 2)}</td><td>{_pct(rec.get('any_intervention'))}</td><td>{cnt['step_up']:,}</td></tr>"
        f"<tr><td>approve</td><td>default</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>{cnt['approve']:,}</td></tr>"
    )
    opt_html = ""
    opt = cp.get("optimized")
    if opt:
        oc = opt["action_counts"]
        opt_html = (
            f'<div class="callout ok"><strong>Multi-action policy recommendation:</strong> '
            f"decline &ge; {_fmt_thr(opt['decline_threshold'])} ({oc['decline']:,}), "
            f"review &ge; {_fmt_thr(opt['review_threshold'])} ({oc['review']:,}), "
            f"step_up &ge; {_fmt_thr(opt['step_up_threshold'])} ({oc['step_up']:,}); "
            f"expected net benefit {_usd(opt['expected_net_benefit'])} "
            f"(loss stopped {_usd(opt['loss_prevented'])}, achieved decline FPR {_pct(opt['achieved_decline_fpr'], 2)}).</div>"
            "<details><summary>Recommended PolicyBundle YAML</summary>"
            f'<pre class="yaml">{html.escape(opt["yaml"])}</pre></details>'
        )
    return (
        '<section id="conformal"><h2>8. Conformal triage and multi-action policy</h2>'
        f'<p class="why">Finite-sample split conformal quantiles calibrated on {cp["n_cal_legit"]:,} earlier legitimate events and evaluated out-of-sample on the latest period. '
        "Conformal bounds guarantee legitimate false-positive rates stay within each tier's budget for exchangeable traffic.</p>"
        f"<table><tr><th>Action</th><th>Conformal cutoff</th><th>Target FPR cap</th><th>Latest achieved FPR</th><th>Cumulative fraud recall</th><th>Latest events</th></tr>{rows}</table>"
        f"{opt_html}</section>"
    )


def _slices_section(r: dict[str, Any]) -> str:
    sl = r.get("slices")
    if not sl or not sl.get("rows"):
        return ""
    col = str(sl["column"])
    has_dr = any("dollar_recall" in row for row in sl["rows"])
    hdr = "<th>Slice</th><th>Events</th><th>Fraud</th><th>Alert rate</th><th>FPR</th><th>Recall</th>"
    if has_dr:
        hdr += "<th>Dollar recall</th>"
    hdr += "<th>PR-AUC</th>"
    body_rows = ""
    for row in sl["rows"]:
        dr_cell = f"<td>{_pct(row.get('dollar_recall'))}</td>" if has_dr else ""
        pr_val = "n/a" if row.get("pr_auc") is None else f"{row['pr_auc']:.3f}"
        body_rows += (
            f"<tr><td>{html.escape(str(row['slice']))}</td><td>{row['n']:,}</td><td>{row['fraud']:,}</td>"
            f"<td>{_pct(row.get('alert_rate'), 2)}</td><td>{_pct(row.get('fpr'), 2)}</td>"
            f"<td>{_pct(row.get('recall'))}</td>{dr_cell}<td>{pr_val}</td></tr>"
        )
    disp = sl.get("disparity") or {}
    gap = disp.get("recall_gap")
    ratio = disp.get("max_fpr_ratio")
    note_parts = []
    if gap is not None:
        note_parts.append(f"recall spread across slices is {_pct(gap)}")
    if ratio is not None:
        note_parts.append(f"max-to-min FPR ratio is {ratio:.2f}x")
    disp_html = (
        f'<p class="small muted">Outcomes dispersion ({html.escape(col)}): {"; ".join(note_parts)}.</p>' if note_parts else ""
    )
    return (
        '<section id="slices"><h2>9. Segment diagnostics (outcomes by slice)</h2>'
        f'<p class="why">Performance under the single global top-{r["summary"]["budget"]:.1%} threshold, broken down by <code>{html.escape(col)}</code>. '
        "Check whether one segment absorbs disproportionate false alerts or loses fraud recall.</p>"
        f"<table><tr>{hdr}</tr>{body_rows}</table>{disp_html}</section>"
    )


def _comparison_section(r: dict[str, Any]) -> str:
    cmp = r.get("comparison")
    if not cmp:
        return ""
    rows = ""
    for name, m in cmp["metrics"].items():
        pct = name in ("recall_at_budget", "dollar_recall")
        fmt = (lambda v: _pct(v, 2)) if pct else (lambda v: "n/a" if v is None else f"{v:.4f}")
        dfmt = (
            (lambda v: "n/a" if v is None else f"{v * 100:+.2f} pp") if pct else (lambda v: "n/a" if v is None else f"{v:+.4f}")
        )
        sig = "yes" if m.get("significant") else "no"
        ci_txt = "n/a" if m.get("lo") is None or m.get("hi") is None else f"[{dfmt(m['lo'])}, {dfmt(m['hi'])}]"
        rows += (
            f"<tr><td>{html.escape(name)}</td><td>{fmt(m.get('champion'))}</td><td>{fmt(m.get('challenger'))}</td>"
            f"<td><strong>{dfmt(m.get('delta'))}</strong></td><td>{ci_txt}</td><td>{sig}</td></tr>"
        )
    return (
        '<section id="comparison"><h2>10. Champion versus challenger (paired comparison)</h2>'
        f'<p class="why">Paired cluster-bootstrap comparison between the primary score and <code>{html.escape(str(cmp.get("challenger_column", "compare_score")))}</code> '
        "on the exact same events and day clusters.</p>"
        f"<table><tr><th>Metric</th><th>Champion</th><th>Challenger</th><th>Delta</th><th>95% CI</th><th>Excludes 0</th></tr>{rows}</table></section>"
    )


def render_report(result: dict[str, Any], *, source: str = "your file", generated: _dt.datetime | None = None) -> str:
    """Return the full HTML document for an :func:`~fraudkernel.audit.run_audit` result."""
    s = result["summary"]
    h = result["headline"]
    tiles = [
        _tile_not_meaningful(f"Recall, {s['queue_per_day']:,}/day queue")
        if "queue" in (s.get("not_meaningful") or [])
        else _tile(f"Recall, {s['queue_per_day']:,}/day queue", h["daily_queue_recall"]),
        _tile("PR-AUC", h["pr_auc"], pct=False, note=_labelled_only_note(s, "pr_auc")),
        _tile("ROC AUC", h["auc"], pct=False, note=_labelled_only_note(s, "auc")),
    ]
    if "dollar_recall" in h:
        tiles.insert(1, _tile("Dollar recall", h["dollar_recall"], note=_labelled_only_note(s, "dollar_recall")))
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in result["notes"])
    warn = ""
    if s.get("selected_sample"):
        warn = (
            f'<p class="why"><strong>Graded on {s["labelled_share"]:.1%} of the file\'s {s["rows_in_file"]:,} rows (the labelled ones): '
            "a selected sample.</strong> Labelled rows are usually the ones your old score chose to send for review, so recall, "
            "PR-AUC and ROC AUC below can be badly biased (an AUC under 0.5 is a typical symptom). The analyst queue is sized from "
            "all rows. Rerun with <code>--unlabelled negative</code> to grade every row.</p>"
        )
        if s.get("low_label_share"):
            warn = f'<div class="callout" style="border:2px solid var(--red);padding:.6rem 1rem;margin:1rem 0">{warn}</div>'
    body = (
        warn
        + f'<div class="tiles">{"".join(tiles)}</div>'
        + _gap_section(result)
        + _queue_section(result)
        + _maturity_section(result)
        + _dollar_section(result)
        + _threshold_section(result)
        + _calibration_section(result)
        + _drift_section(result)
        + _conformal_section(result)
        + _slices_section(result)
        + _comparison_section(result)
        + _provenance(result)
        + '<section id="limits"><h2>What this audit does not tell you</h2><ul class="notes">'
        "<li>It grades the scores you supplied. It does not retrain anything, so it cannot say what a better model would do, and it cannot detect whether the scores came from a model that saw the future.</li>"
        "<li>The latest-period view assumes your scores were produced without seeing the future. If they were produced by a model trained on the whole file, every number here is optimistic.</li>"
        f"<li>PR-AUC is only meaningful next to its no-skill baseline, the fraud rate: {s['fraud_rate']:.3%}.</li>"
        f"{notes}</ul></section>"
    )
    when = (generated or _dt.datetime.now(_dt.timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    lede = (
        f"{s['rows']:,} events, {s['fraud']:,} fraud ({s['fraud_rate']:.2%}), {s['start']} to {s['end']} "
        f"({s['days']:.0f} days). Source: {html.escape(source)}."
    )
    if s.get("selected_sample"):
        lede += f" Graded on {s['labelled_share']:.1%} of {s['rows_in_file']:,} rows (labelled only; selected sample)."

    tpl = resources.files("fraudkernel.audit").joinpath("template.html").read_text(encoding="utf-8")
    return Template(tpl).substitute(
        font_faces=_font_faces(),
        root_vars=_ROOT_VARS,
        title="How honest is this fraud score?",
        lede=lede,
        body=body,
        generated=f"Generated {when}.",
    )


def write_report(result: dict[str, Any], path: str | Path, *, source: str = "your file") -> Path:
    """Write the report to ``path`` (parent folders are created) and return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_report(result, source=source), encoding="utf-8")
    return p
