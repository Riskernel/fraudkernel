"""The Sparkov proof script runs end to end on a small file with Sparkov's column layout (a made-up fixture, not Sparkov data)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudkernel.audit import audit_file
from fraudkernel.audit.svg import bar_chart, line_chart

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sparkov_proof.py"


def load_script():
    spec = importlib.util.spec_from_file_location("sparkov_proof", SCRIPT)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["sparkov_proof"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def sparkov_shaped(n: int = 3_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < 0.04
    amt = np.where(fraud, rng.uniform(200, 1200, n), rng.lognormal(3.5, 0.8, n)).round(2)
    t = pd.Timestamp("2020-06-21") + pd.to_timedelta(np.sort(rng.uniform(0, 120 * 86_400, n)), unit="s")
    lat, lon = rng.uniform(30, 45, n), rng.uniform(-110, -80, n)
    return pd.DataFrame(
        {
            "trans_date_trans_time": t.strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": rng.integers(1, 60, n),
            "category": rng.choice(["gas_transport", "grocery_pos", "shopping_net", "misc_pos"], n),
            "amt": amt,
            "gender": rng.choice(["M", "F"], n),
            "lat": lat,
            "long": lon,
            "city_pop": rng.integers(500, 500_000, n),
            "dob": "1985-03-04",
            "merch_lat": lat + rng.normal(0, 0.3, n),
            "merch_long": lon + rng.normal(0, 0.3, n),
            "is_fraud": fraud.astype(int),
        }
    )


def test_features_use_only_the_cards_past():
    mod = load_script()
    df = sparkov_shaped(500)
    X = mod.sparkov_features(df)
    first = df.groupby("cc_num").head(1).index
    assert (X.loc[first, "card_prior_n"] == 0).all()
    assert X["card_prior_n"].max() > 3
    assert not X.isna().any().any()


def test_script_scores_the_later_half_and_the_audit_reads_it(tmp_path):
    mod = load_script()
    scored = mod.score_holdout(sparkov_shaped(), train_frac=0.5)
    assert len(scored) == 1_500 and list(scored.columns) == ["event_time", "amount", "is_fraud", "score"]
    assert scored["event_time"].is_monotonic_increasing
    scored.to_parquet(tmp_path / "s.parquet", index=False)
    res = audit_file(tmp_path / "s.parquet", tmp_path / "r.html")
    assert res["maturity"] is None and (tmp_path / "r.html").exists()
    assert res["headline"]["auc"]["estimate"] > 0.8  # the fixture's fraud amounts are very different on purpose


def test_score_holdout_refuses_a_half_without_fraud():
    mod = load_script()
    df = sparkov_shaped()
    df.loc[: len(df) // 2 + 10, "is_fraud"] = 0  # the earlier half (and a little more) has no fraud
    with pytest.raises(ValueError, match=r"train \(first\) half.*0 fraud"):
        mod.score_holdout(df, train_frac=0.5)


def test_loads_generator_output_folder_and_scores_it(tmp_path):
    mod = load_script()
    base = sparkov_shaped(1_200, seed=1)
    stamp = pd.to_datetime(base["trans_date_trans_time"])
    gen = base.drop(columns="trans_date_trans_time").assign(
        trans_date=stamp.dt.strftime("%Y-%m-%d"), trans_time=stamp.dt.strftime("%H:%M:%S")
    )
    gen.iloc[:600].to_csv(tmp_path / "adults_2550_female_rural.csv", sep="|", index=False)
    gen.iloc[600:].to_csv(tmp_path / "adults_2550_male_urban.csv", sep="|", index=False)
    pd.DataFrame({"cc_num": [1], "first": ["A"]}).to_csv(tmp_path / "customers.csv", sep="|", index=False)
    df = mod.load_sparkov(tmp_path)
    assert len(df) == 1_200 and "trans_date_trans_time" in df.columns
    assert df["trans_date_trans_time"].iloc[0].count(":") == 2
    scored = mod.score_holdout(df)
    assert len(scored) == 600 and scored["score"].between(0, 1).all()
    # a comma-delimited Kaggle-layout single file still loads
    base.to_csv(tmp_path / "kaggle.csv", index=False)
    assert len(mod.load_sparkov(tmp_path / "kaggle.csv")) == 1_200


def test_svg_helpers_handle_gaps_and_empty_input():
    assert "Not enough data" in line_chart([("a", [], [], "#000")], x_label="x", y_label="y")
    assert "Not enough data" in bar_chart(["a"], [float("nan")], y_label="y")
    svg = line_chart([("a", [0, 1, 2], [0.1, None, 0.3], "#000")], x_label="x", y_label="y", marker_x=1)  # type: ignore[list-item]
    assert svg.count("<path") == 1 and "stroke-dasharray" in svg
    assert bar_chart(["a", "b"], [0.2, float("nan")], y_label="y").count("<rect") == 1


def test_script_is_gitignored_for_data_but_not_code():
    gi = (SCRIPT.parents[1] / ".gitignore").read_text()
    assert "sparkov_scored" in gi
    pytest.importorskip("sklearn")
