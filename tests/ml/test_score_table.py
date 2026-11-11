import importlib.util
from pathlib import Path

import pytest
from toy import toy_world

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "score_table.py"


@pytest.fixture(scope="module")
def st():
    spec = importlib.util.spec_from_file_location("score_table", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _render(st, timing=False):
    frames = {"toy_a": toy_world(4000, 0), "toy_b": toy_world(4000, 1)}
    table = st.build_table(frames, budget=0.01, seed=0, timing=timing)
    return table, st.render_markdown(table.drop(columns="score_us_median", errors="ignore"), 0.01, 4000, 0)


def test_table_is_reproducible_byte_for_byte(st):
    t1, md1 = _render(st)
    t2, md2 = _render(st)
    assert md1 == md2
    assert t1.to_csv(float_format="%.6f") == t2.to_csv(float_format="%.6f")
    assert len(t1) == 2 * (4 * 5 + 2)  # scenarios x (baselines x protocols + 2 legacy gradient-boosting rows)
    assert "score_us" not in md1 and "timestamp" not in md1.lower()


def test_timing_columns_stay_out_of_the_table(st):
    t, md = _render(st, timing=True)
    assert "score_us_median" in t.columns
    assert "score_us" not in md
