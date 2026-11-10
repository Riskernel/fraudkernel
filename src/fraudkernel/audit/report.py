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


def _tile(k: str, d: dict[str, Any], pct: bool = True) -> str:
    est = d.get("estimate")
    v = _pct(est) if pct else ("n/a" if est is None else f"{est:.3f}")
    return f'<div class="tile"><div class="k">{html.escape(k)}</div><div class="v">{v}</div><div class="ci">{_ci(d, pct)}</div></div>'


def _gap_section(r: dict[str, Any]) -> str:
    g = r["split_gap"]
    rnd, lat = g["random"], g["latest"]
    rv, lv = rnd.get("estimate"), lat.get("estimate")
    rows = ""
    for name, d, colour in (("Random split", rnd, svg.BLUE), ("Latest period", lat, svg.RED)):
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
            f'<div class="callout"><strong>Random testing flatters this score by {_pct(gv)} points of recall.</strong> '
            f"A random split mixes the future into the past; the latest {g['test_frac']:.0%} of events, scored the way production sees them, "
            f"catches less. Quote the lower number.</div>"
        )
    elif gv < -0.05:
        call = (
            f'<div class="callout ok">The latest period scores <strong>{_pct(-gv)} points higher</strong> than a random sample. '
            f"The score did not decay in this file. Check the intervals: with little fraud this can be noise.</div>"
        )
    else:
        call = f'<div class="callout ok">The two protocols agree within {_pct(abs(gv))} points on this file. The score held up over time here.</div>'
    wins = r["windows"]
    chart = svg.line_chart(
        [("Recall by window", [w["start_day"] for w in wins], [w["recall"] for w in wins], svg.TEAL)],
        x_label="Days since first event (start of each window)", y_label=f"Recall at top {g['budget']:.1%}", y_max=1.0,
        title="Recall by time window",
    )  # fmt: skip
    return (
        '<section id="split"><h2>1. Random split versus time split</h2>'
        f'<p class="why">The same scores, the same alert budget ({g["budget"]:.1%} of events), tested two ways. Recall is the share of fraud that lands in the queue.</p>'
        f'<div class="gap">{rows}</div>{call}'
        f'<p class="small muted">Random: {_ci(rnd)}. Latest: {_ci(lat)}.</p>{chart}</section>'
    )


def _queue_section(r: dict[str, Any]) -> str:
    d = r["daily_queue"]
    rec = d["recall"]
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
        "and the measured recall moves with the age of the answer key.</p>"
        f"{chart}<table><tr><th>Graded after</th><th>Fraud labelled</th><th>Measured recall</th><th>Fraud seen</th></tr>{rows}</table></section>"
    )


def _dollar_section(r: dict[str, Any]) -> str:
    d = r["dollars"]
    if not d:
        return '<section id="dollars"><h2>4. Dollar recall</h2><p class="muted">No amount column was given, so this section is omitted. Pass --amount.</p></section>'
    dr = r["headline"]["dollar_recall"]
    diff = (d["dollar_recall"] or 0) - (d["count_recall"] or 0)
    word = "more" if diff >= 0 else "fewer"
    return (
        '<section id="dollars"><h2>4. Dollar recall</h2>'
        '<p class="why">Counting frauds treats a $5 fraud and a $5,000 fraud the same. Dollar recall weighs each by its amount.</p>'
        f'<p><strong style="font-size:1.6rem">{_pct(dr.get("estimate"))}</strong> of fraud dollars caught '
        f'<span class="muted">({_ci(dr)})</span></p>'
        f"<p>{_usd(d['caught_dollars'])} of {_usd(d['fraud_dollars'])} in the queue at the top {r['summary']['budget']:.1%}. "
        f"Against count recall of {_pct(d['count_recall'])}, the queue catches {_pct(abs(diff))} points {word} by value than by number.</p></section>"
    )


def _near_best(t: dict[str, Any]) -> tuple[list[float], list[float]]:
    """The part of the net-benefit curve worth drawing: out to five times the best alert count."""
    xs, ys = t["curve"]["alerts"], t["curve"]["net_benefit"]
    limit = max(5 * t["alerts"], 20 * xs[1]) if len(xs) > 1 else float("inf")
    keep = [i for i, x in enumerate(xs) if x <= limit]
    return [xs[i] for i in keep], [ys[i] for i in keep]


def _threshold_section(r: dict[str, Any]) -> str:
    t = r["threshold"]
    if not t:
        return ""
    chart = svg.line_chart(
        [("Net benefit", *_near_best(t), svg.TEAL)],
        x_label="Alerts raised (highest scores first)", y_label="Net benefit, USD", pct=False,
        marker_x=t["alerts"] if t["alerts"] else None, title="Net benefit by alert count",
    )  # fmt: skip
    if not t["alerts"]:
        head = '<div class="callout">At these costs, no threshold pays for itself: every alert costs more than the fraud it stops.</div>'
    else:
        head = (
            f'<div class="callout ok"><strong>Alert on score at or above {t["threshold"]:.4g}</strong>: {t["alerts"]:,} alerts '
            f"({t['alert_share']:.2%} of events), net benefit {_usd(t['net_benefit'])} "
            f"({_usd(t['loss_prevented'])} stopped, {_usd(t['review_cost'])} review, {_usd(t['friction_cost'])} friction).</div>"
        )
    return (
        '<section id="threshold"><h2>5. Cost-optimal threshold</h2>'
        f'<p class="why">With review cost ${t["review_cost_usd"]:,.2f} per alert, friction ${t["friction_cost_usd"]:,.2f} per false alert and '
        f"{t['loss_rate']:.0%} of an alerted fraud's amount stopped. These costs are illustrative defaults from the cost model: replace them with yours "
        "(--review-cost, --friction-cost, --loss-rate) before acting on the threshold.</p>"
        f"{head}{chart}</section>"
    )


def _calibration_section(r: dict[str, Any]) -> str:
    c = r["calibration"]
    if not c:
        return ""
    tab = c["table"]
    chart = svg.line_chart(
        [("Observed fraud rate", tab["mean_score"], tab["fraud_rate"], svg.TEAL),
         ("Perfect calibration", [0, max(tab["mean_score"] + [0.01])], [0, max(tab["mean_score"] + [0.01])], svg.MUTED)],
        x_label="Mean score in bin", y_label="Observed fraud rate", title="Reliability curve",
    )  # fmt: skip
    return (
        '<section id="calibration"><h2>6. Calibration</h2>'
        '<p class="why">If the score is a probability, 2% scores should be fraud about 2% of the time. Ten equal-count bins, lowest to highest score.</p>'
        f"<p>Brier score <strong>{c['brier']:.5f}</strong> (predicting the base rate for everyone: {c['brier_baseline']:.5f}); "
        f"expected calibration error <strong>{c['ece']:.4f}</strong>.</p>{chart}</section>"
    )


def render_report(result: dict[str, Any], *, source: str = "your file", generated: _dt.datetime | None = None) -> str:
    """Return the full HTML document for an :func:`~fraudkernel.audit.run_audit` result."""
    s = result["summary"]
    h = result["headline"]
    tiles = [
        _tile(f"Recall, {s['queue_per_day']:,}/day queue", h["daily_queue_recall"]),
        _tile("PR-AUC", h["pr_auc"], pct=False),
        _tile("ROC AUC", h["auc"], pct=False),
    ]
    if "dollar_recall" in h:
        tiles.insert(1, _tile("Dollar recall", h["dollar_recall"]))
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in result["notes"])
    body = (
        f'<div class="tiles">{"".join(tiles)}</div>'
        + _gap_section(result)
        + _queue_section(result)
        + _maturity_section(result)
        + _dollar_section(result)
        + _threshold_section(result)
        + _calibration_section(result)
        + '<section id="limits"><h2>What this audit does not tell you</h2><ul class="notes">'
        "<li>It grades the scores you supplied. It does not retrain anything, so it cannot say what a better model would do.</li>"
        "<li>The latest-period view assumes your scores were produced without seeing the future. If they were produced by a model trained on the whole file, every number here is optimistic.</li>"
        f"<li>PR-AUC is only meaningful next to its no-skill baseline, the fraud rate: {s['fraud_rate']:.3%}.</li>"
        f"{notes}</ul></section>"
    )
    when = (generated or _dt.datetime.now(_dt.timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    lede = (
        f"{s['rows']:,} events, {s['fraud']:,} fraud ({s['fraud_rate']:.2%}), {s['start']} to {s['end']} "
        f"({s['days']:.0f} days). Source: {html.escape(source)}."
    )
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
