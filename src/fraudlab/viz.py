"""fraudlab.viz: one chart style for every notebook and figure.

Needs the ``viz`` extra (``pip install "fraudlab[viz]"``). Not imported by ``import fraudlab``.

The palette is a single named constant, :data:`PALETTE`, so a README image, the docs theme and a chart
can share it. The four categorical hues passed a colour-vision-deficiency and contrast check (adjacent
pairs at least 13 delta-E under deuteranopia, at least 3:1 against the surface); ``muted`` is for
context, never a series.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

try:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
except ImportError as err:  # pragma: no cover - exercised only without the extra
    raise ImportError('fraudlab.viz needs matplotlib: pip install "fraudlab[viz]"') from err

import numpy as np
from matplotlib.ticker import FuncFormatter

__all__ = [
    "FOOTER", "PALETTE", "SERIES", "bars", "before_after", "case_timeline", "figure", "histogram", "style",
    "use_style",
]  # fmt: skip

PALETTE: dict[str, str] = {
    "surface": "#fcfcfb",
    "ink": "#1f2933",  # text, primary
    "muted": "#6b7280",  # secondary text, context marks
    "grid": "#e5e7eb",
    "blue": "#2c7fb8",
    "red": "#c0392b",  # loss, alert, the thing to look at
    "teal": "#2a9d8f",
    "amber": "#a87400",
}
SERIES: list[str] = [PALETTE[k] for k in ("blue", "red", "teal", "amber")]  # fixed order, never cycled
FOOTER = "fraudlab: illustrative simulation, not measured data"

_RC: dict[str, Any] = {
    "figure.facecolor": PALETTE["surface"], "axes.facecolor": PALETTE["surface"], "savefig.facecolor": PALETTE["surface"],
    "axes.edgecolor": PALETTE["grid"], "axes.labelcolor": PALETTE["muted"], "axes.titlecolor": PALETTE["ink"],
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES), "grid.color": PALETTE["grid"], "grid.linewidth": 0.8,
    "xtick.color": PALETTE["muted"], "ytick.color": PALETTE["muted"], "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "text.color": PALETTE["ink"], "font.family": "sans-serif", "legend.frameon": False, "legend.fontsize": 8.5,
    "lines.linewidth": 2.0, "figure.dpi": 100, "savefig.dpi": 150,
}  # fmt: skip


def _thousands(v: float, _pos: int) -> str:
    return f"{v:,.2g}" if abs(v) < 1 else f"{v:,.0f}"


def use_style() -> None:
    """Apply the fraudlab style to every figure made from now on."""
    matplotlib.rcParams.update(_RC)


@contextmanager
def style() -> Iterator[None]:
    """Apply the fraudlab style inside a ``with`` block only."""
    with matplotlib.rc_context(_RC):
        yield


def figure(title: str, subtitle: str = "", ncols: int = 1, size: tuple[float, float] = (9.0, 3.6)) -> tuple[Figure, Any]:
    """A styled figure with a left-aligned headline, a one-line subtitle and the standard footer."""
    use_style()
    fig, axes = plt.subplots(1, ncols, figsize=size)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=PALETTE["ink"])
    if subtitle:
        fig.text(0.01, 0.885, subtitle, ha="left", fontsize=9, color=PALETTE["muted"])
    fig.text(0.99, 0.01, FOOTER, ha="right", fontsize=7, color=PALETTE["muted"])
    fig.subplots_adjust(top=0.78, bottom=0.2, left=0.07, right=0.98, wspace=0.28)
    return fig, axes


def bars(ax: Axes, labels: Sequence[str], values: Sequence[float], colors: Sequence[str] | None = None,
         fmt: str = "{:,.0f}") -> None:  # fmt: skip
    """Thin bars from the baseline with the value written on each bar (direct labels)."""
    colors = list(colors) if colors is not None else [PALETTE["blue"]] * len(values)
    ax.bar(list(labels), list(values), color=colors, width=0.55)
    top = max(max(values, default=0.0), 1e-12)
    for i, v in enumerate(values):
        ax.text(i, v + 0.02 * top, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=PALETTE["ink"])
    ax.set_ylim(0, top * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.grid(axis="x", visible=False)


def histogram(ax: Axes, values: Sequence[float], bins: int = 20, color: str | None = None, xlabel: str = "",
              median: bool = True) -> None:  # fmt: skip
    """Histogram with a dashed median line labelled in place."""
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v)]
    ax.hist(v, bins=bins, color=color or PALETTE["blue"], edgecolor=PALETTE["surface"], linewidth=1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    if median and v.size:
        m = float(np.median(v))
        ax.axvline(m, color=PALETTE["ink"], linestyle="--", linewidth=1.2)
        ax.text(m, ax.get_ylim()[1] * 0.95, f" median {m:,.0f}", color=PALETTE["ink"], fontsize=8.5, va="top")


def before_after(ax: Axes, labels: Sequence[str], before: Sequence[float], after: Sequence[float],
                 names: tuple[str, str] = ("before", "after"), fmt: str = "{:,.0f}") -> None:  # fmt: skip
    """Paired bars: two measures per group, the second in the alert colour."""
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, list(before), w - 0.04, color=PALETTE["blue"], label=names[0])
    ax.bar(x + w / 2, list(after), w - 0.04, color=PALETTE["red"], label=names[1])
    top = max(max(before, default=0.0), max(after, default=0.0), 1e-12)
    for xs, vals in ((x - w / 2, before), (x + w / 2, after)):
        for xi, v in zip(xs, vals, strict=True):
            ax.text(xi, v + 0.02 * top, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, list(labels))
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, top * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)


def case_timeline(ax: Axes, times: Sequence[Any], kinds: Sequence[str], amounts: Sequence[float] | None = None,
                  highlight: Sequence[bool] | None = None) -> None:  # fmt: skip
    """One case as events on a time axis: a row per event kind, marker area by amount, alerts in red."""
    kinds = [str(k) for k in kinds]
    rows = {k: i for i, k in enumerate(dict.fromkeys(kinds))}
    y = np.array([rows[k] for k in kinds])
    amt = np.asarray(amounts if amounts is not None else np.ones(len(kinds)), dtype=float)
    size = 30 + 150 * amt / max(float(amt.max(initial=0.0)), 1e-12)
    hl = np.asarray(highlight if highlight is not None else np.zeros(len(kinds), bool), dtype=bool)
    ax.scatter(np.asarray(times)[~hl], y[~hl], s=size[~hl], color=PALETTE["blue"], edgecolor=PALETTE["surface"], linewidth=1.5)
    ax.scatter(np.asarray(times)[hl], y[hl], s=size[hl], color=PALETTE["red"], edgecolor=PALETTE["surface"], linewidth=1.5)
    ax.set_yticks(list(rows.values()), list(rows))
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    for lab in ax.get_xticklabels():
        lab.set_rotation(20)
        lab.set_ha("right")
