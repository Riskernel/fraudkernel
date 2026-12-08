"""Tiny inline-SVG charts for the audit report (no plotting dependency, no external assets)."""

from __future__ import annotations

import html
import math
from collections.abc import Sequence

from .._palette import PALETTE

INK = PALETTE["ink"]
MUTED = PALETTE["muted"]
RULE = PALETTE["grid"]
TEAL = PALETTE["teal"]
BLUE = PALETTE["blue"]
AMBER = PALETTE["amber"]
RED = PALETTE["red"]

_W, _H = 640, 260
_L, _R, _T, _B = 66, 34, 30, 40  # right margin clears the half-width of the last x tick label


def _ok(v: object) -> bool:
    """True for a real, finite number (None and NaN are gaps)."""
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _nice_max(v: float) -> float:
    if not _ok(v) or v <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * p:
            return m * p
    return 10 * p


def _fmt(v: float, pct: bool) -> str:
    return f"{v * 100:.0f}%" if pct else (f"{v:,.0f}" if abs(v) >= 10 else f"{v:.3g}")


def line_chart(
    series: Sequence[tuple[str, Sequence[float], Sequence[float], str]],
    *,
    x_label: str,
    y_label: str,
    pct: bool = True,
    y_max: float | None = None,
    marker_x: float | None = None,
    title: str = "",
) -> str:
    """Line chart of ``(name, xs, ys, colour)`` series; NaN points break the line. Returns an ``<svg>`` string."""
    pts = [(x, y) for _, xs, ys, _ in series for x, y in zip(xs, ys, strict=True) if _ok(x) and _ok(y)]
    if not pts:
        return '<p class="muted">Not enough data to draw this chart.</p>'
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    if x1 == x0:
        x1 = x0 + 1
    lo = min(0.0, min(p[1] for p in pts))
    hi = y_max if y_max is not None else _nice_max(max(p[1] for p in pts))
    if lo < 0:  # round both ends to the same nice step so every tick label is a round number
        step = _nice_max(max(hi - lo, 1e-9) / 4)
        lo, hi = math.floor(lo / step) * step, max(hi, math.ceil(max(p[1] for p in pts) / step) * step)
        step = _nice_max((hi - lo) / 4)
        hi = lo + 4 * step
    if hi <= lo:
        hi = lo + 1

    def px(x: float) -> float:
        return _L + (x - x0) / (x1 - x0) * (_W - _L - _R)

    def py(y: float) -> float:
        return _H - _B - (y - lo) / (hi - lo) * (_H - _T - _B)

    out = [f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="{_esc(title or y_label)}" class="chart">']
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        out.append(f'<line x1="{_L}" x2="{_W - _R}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{RULE}"/>')
        out.append(f'<text x="{_L - 8}" y="{py(v) + 4:.1f}" text-anchor="end" class="tick">{_fmt(v, pct)}</text>')
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        out.append(f'<text x="{px(v):.1f}" y="{_H - _B + 16}" text-anchor="middle" class="tick">{_fmt(v, False)}</text>')
    out.append(f'<text x="{(_L + _W - _R) / 2:.0f}" y="{_H - 6}" text-anchor="middle" class="axis">{_esc(x_label)}</text>')
    out.append(
        f'<text x="12" y="{(_T + _H - _B) / 2:.0f}" text-anchor="middle" class="axis" transform="rotate(-90 12 {(_T + _H - _B) / 2:.0f})">{_esc(y_label)}</text>'
    )
    if marker_x is not None and x0 <= marker_x <= x1:
        out.append(
            f'<line x1="{px(marker_x):.1f}" x2="{px(marker_x):.1f}" y1="{_T}" y2="{_H - _B}" stroke="{RED}" stroke-dasharray="4 3"/>'
        )
    for k, (name, xs, ys, colour) in enumerate(series):
        d, pen = "", False
        for x, y in zip(xs, ys, strict=True):
            if _ok(x) and _ok(y):
                d += f"{'L' if pen else 'M'}{px(x):.1f} {py(y):.1f} "
                pen = True
            else:
                pen = False
        out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2.2" stroke-linejoin="round"/>')
        if len(xs) <= 40:
            out += [
                f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3" fill="{colour}"/>'
                for x, y in zip(xs, ys, strict=True)
                if _ok(x) and _ok(y)
            ]
        out.append(f'<text x="{_L + 8 + 150 * k}" y="16" class="legend" fill="{colour}">&#9632; {_esc(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def bar_chart(
    labels: Sequence[str], values: Sequence[float], *, y_label: str, pct: bool = True, colour: str = TEAL, title: str = ""
) -> str:
    """Vertical bars (NaN values are drawn as gaps). Returns an ``<svg>`` string."""
    vals = [v for v in values if _ok(v)]
    if not vals:
        return '<p class="muted">Not enough data to draw this chart.</p>'
    hi = _nice_max(max(vals))
    n = len(values)
    slot = (_W - _L - _R) / n
    bw = min(48.0, slot * 0.62)
    out = [f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="{_esc(title or y_label)}" class="chart">']
    for i in range(5):
        v = hi * i / 4
        y = _H - _B - v / hi * (_H - _T - _B)
        out.append(f'<line x1="{_L}" x2="{_W - _R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{RULE}"/>')
        out.append(f'<text x="{_L - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{_fmt(v, pct)}</text>')
    step = max(1, math.ceil(n / 12))
    for i, (lab, v) in enumerate(zip(labels, values, strict=True)):
        cx = _L + slot * (i + 0.5)
        if _ok(v):
            h = v / hi * (_H - _T - _B)
            out.append(
                f'<rect x="{cx - bw / 2:.1f}" y="{_H - _B - h:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="2" fill="{colour}"/>'
            )
        if i % step == 0:
            out.append(f'<text x="{cx:.1f}" y="{_H - _B + 16}" text-anchor="middle" class="tick">{_esc(lab)}</text>')
    out.append(
        f'<text x="12" y="{(_T + _H - _B) / 2:.0f}" text-anchor="middle" class="axis" transform="rotate(-90 12 {(_T + _H - _B) / 2:.0f})">{_esc(y_label)}</text>'
    )
    out.append("</svg>")
    return "".join(out)


def grouped_bar_chart(
    labels: Sequence[str],
    series_a: Sequence[float],
    series_b: Sequence[float],
    *,
    name_a: str,
    name_b: str,
    y_label: str,
    pct: bool = True,
    colour_a: str = BLUE,
    colour_b: str = TEAL,
    title: str = "",
) -> str:
    """Side-by-side vertical bars comparing two series across shared buckets. Returns an ``<svg>`` string."""
    vals = [v for v in (*series_a, *series_b) if _ok(v)]
    if not vals or len(labels) == 0:
        return '<p class="muted">Not enough data to draw this chart.</p>'
    hi = _nice_max(max(vals))
    n = len(labels)
    slot = (_W - _L - _R) / n
    bw = min(22.0, slot * 0.36)
    gap = min(3.0, slot * 0.06)
    out = [f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="{_esc(title or y_label)}" class="chart">']
    for i in range(5):
        v = hi * i / 4
        y = _H - _B - v / hi * (_H - _T - _B)
        out.append(f'<line x1="{_L}" x2="{_W - _R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{RULE}"/>')
        out.append(f'<text x="{_L - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{_fmt(v, pct)}</text>')
    step = max(1, math.ceil(n / 12))
    for i, (lab, va, vb) in enumerate(zip(labels, series_a, series_b, strict=True)):
        cx = _L + slot * (i + 0.5)
        if _ok(va):
            ha = va / hi * (_H - _T - _B)
            out.append(
                f'<rect x="{cx - bw - gap / 2:.1f}" y="{_H - _B - ha:.1f}" width="{bw:.1f}" height="{ha:.1f}" rx="2" fill="{colour_a}"/>'
            )
        if _ok(vb):
            hb = vb / hi * (_H - _T - _B)
            out.append(
                f'<rect x="{cx + gap / 2:.1f}" y="{_H - _B - hb:.1f}" width="{bw:.1f}" height="{hb:.1f}" rx="2" fill="{colour_b}"/>'
            )
        if i % step == 0:
            out.append(f'<text x="{cx:.1f}" y="{_H - _B + 16}" text-anchor="middle" class="tick">{_esc(lab)}</text>')
    out.append(f'<text x="{_L + 8}" y="16" class="legend" fill="{colour_a}">&#9632; {_esc(name_a)}</text>')
    out.append(f'<text x="{_L + 168}" y="16" class="legend" fill="{colour_b}">&#9632; {_esc(name_b)}</text>')
    out.append(
        f'<text x="12" y="{(_T + _H - _B) / 2:.0f}" text-anchor="middle" class="axis" transform="rotate(-90 12 {(_T + _H - _B) / 2:.0f})">{_esc(y_label)}</text>'
    )
    out.append("</svg>")
    return "".join(out)
