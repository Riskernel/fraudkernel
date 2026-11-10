"""fraudkernel.viz: the shared chart style is applied, charts draw, and bad input does not crash."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fraudkernel import viz  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_palette_is_one_system():
    assert len(viz.SERIES) == 4 and len(set(viz.SERIES)) == 4
    assert all(c.startswith("#") and len(c) == 7 for c in viz.PALETTE.values())
    assert viz.SERIES == [viz.PALETTE[k] for k in ("blue", "red", "teal", "amber")]


def test_figure_carries_title_footer_and_style():
    fig, ax = viz.figure("Headline", "one line of context")
    texts = [t.get_text() for t in fig.texts]
    assert "one line of context" in texts and viz.FOOTER in texts
    assert fig._suptitle.get_text() == "Headline"
    assert matplotlib.colors.same_color(ax.figure.get_facecolor(), viz.PALETTE["surface"])
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()


def test_style_context_does_not_leak():
    before = matplotlib.rcParams["axes.titlesize"]
    with viz.style():
        assert matplotlib.rcParams["axes.titleweight"] == "bold"
        assert matplotlib.rcParams["axes.prop_cycle"].by_key()["color"] == viz.SERIES
    assert matplotlib.rcParams["axes.titlesize"] == before


def test_bars_label_every_bar_and_handle_empty_and_zero():
    fig, ax = viz.figure("t")
    viz.bars(ax, ["a", "b"], [10, 25], fmt="{:.0f}")
    assert [t.get_text() for t in ax.texts] == ["10", "25"]
    fig2, ax2 = viz.figure("empty")
    viz.bars(ax2, [], [])
    fig3, ax3 = viz.figure("zeros")
    viz.bars(ax3, ["a"], [0.0])
    assert ax3.get_ylim()[0] == 0


def test_histogram_marks_median_and_ignores_nan():
    fig, ax = viz.figure("t")
    viz.histogram(ax, [1.0, 2.0, 3.0, np.nan, np.inf], bins=3, xlabel="x")
    assert any("median 2" in t.get_text() for t in ax.texts)
    fig2, ax2 = viz.figure("t")
    viz.histogram(ax2, [], bins=3)  # all-empty input must not raise
    assert not ax2.texts


def test_before_after_draws_two_bar_series():
    fig, ax = viz.figure("t")
    viz.before_after(ax, ["x", "y"], [3, 4], [1, 2], names=("loss", "after alert"))
    assert len(ax.patches) == 4 and ax.get_legend() is not None


def test_case_timeline_rows_follow_event_kinds_and_highlight():
    t = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
    fig, ax = viz.figure("t")
    viz.case_timeline(ax, t, ["login", "payout_change", "withdrawal"], [0, 0, 500.0], [False, True, False])
    assert [x.get_text() for x in ax.get_yticklabels()] == ["login", "payout_change", "withdrawal"]
    assert len(ax.collections) == 2


def test_figure_saves_to_png(tmp_path):
    fig, ax = viz.figure("t")
    viz.bars(ax, ["a"], [1])
    out = tmp_path / "f.png"
    fig.savefig(out)
    assert out.stat().st_size > 1000
