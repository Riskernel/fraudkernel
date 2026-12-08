"""Geometry guard for the audit charts: no tick label may run past the SVG edge."""

import re

from fraudkernel.audit import svg

# IBM Plex Sans digits are about 0.6 em wide; ticks are 11 px, so 7 px per character is a safe upper bound.
CHAR_PX = 7.0


def _middle_labels(markup: str) -> list[tuple[float, str]]:
    found = re.findall(r'<text x="([\d.]+)" y="[\d.]+" text-anchor="middle" class="tick">([^<]*)</text>', markup)
    return [(float(x), t) for x, t in found]


def test_last_x_tick_label_fits_inside_the_chart():
    xs = [0.0, 0.00396, 0.00791, 0.0119, 0.0158]  # the calibration chart's x range: mean score per bin
    markup = svg.line_chart([("Observed", xs, [0.0, 0.02, 0.04, 0.07, 0.097], "#000")], x_label="score", y_label="rate")
    labels = _middle_labels(markup)
    assert labels[-1][1] == "0.0158"
    for x, text in labels:
        assert x - len(text) * CHAR_PX / 2 >= 0, f"{text} clipped on the left"
        assert x + len(text) * CHAR_PX / 2 <= svg._W, f"{text} clipped on the right"


def test_bar_chart_last_label_fits():
    markup = svg.bar_chart(["a", "b", "2026-11-10"], [0.1, 0.2, 0.3], y_label="rate")
    for x, text in _middle_labels(markup):
        assert x + len(text) * CHAR_PX / 2 <= svg._W


def test_empty_and_nan_series_do_not_crash():
    assert "Not enough data" in svg.line_chart([("s", [], [], "#000")], x_label="x", y_label="y")
    assert "Not enough data" in svg.bar_chart(["a"], [float("nan")], y_label="y")
