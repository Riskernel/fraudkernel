"""Proof run: score a Sparkov file with a simple model, then audit the scores.

    python scripts/sparkov_proof.py PATH [--out-dir results] [--max-rows 400000]

PATH is a Kaggle-layout CSV (comma-delimited, one ``trans_date_trans_time`` column) or the output folder of the
Sparkov generator (pipe-delimited files, ``trans_date`` and ``trans_time`` columns, one file per customer profile).

Sparkov (the simulated credit-card set by Brandon Harris, CC0 on Kaggle; generator on GitHub) is downloaded
from source and never committed. The script trains scikit-learn gradient boosting on the first half of the
file by time, scores the second half, writes ``sparkov_scored.parquet`` next to the report (ignored by git,
see .gitignore), and calls ``fraudkernel audit`` on it, then writes ``sparkov_audit.json``, the one source the
README and docs cite. Sparkov carries no label-arrival time, so the audit omits
the label-maturity section for this file; the simulator demo (scripts/audit_demo.py) covers that view.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TIME, AMOUNT, LABEL = "trans_date_trans_time", "amt", "is_fraud"


def _read_one(path: Path) -> pd.DataFrame:
    """Read one Sparkov file, sniffing a pipe or comma delimiter from its header line."""
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
    sep = "|" if first.count("|") > first.count(",") else ","
    return pd.read_csv(path, sep=sep)


def load_sparkov(path: str | Path) -> pd.DataFrame:
    """Load a Sparkov CSV, or every transaction file in a generator output folder, into one frame.

    Handles both layouts: Kaggle (comma, ``trans_date_trans_time``) and the generator (pipe, separate
    ``trans_date`` and ``trans_time``). Files in a folder that carry no transactions (the generator also writes
    ``customers.csv``) are skipped.
    """
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    frames = []
    for f in files:
        part = _read_one(f)
        if TIME in part.columns or {"trans_date", "trans_time"} <= set(part.columns):
            frames.append(part)
    if not frames:
        raise ValueError(f"no Sparkov transaction files found at {path}")
    df = pd.concat(frames, ignore_index=True)
    if TIME not in df.columns:
        df[TIME] = df["trans_date"].astype(str) + " " + df["trans_time"].astype(str)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns="Unnamed: 0")
    return df


def sparkov_features(df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time features: row-level fields plus each card's own history *before* the event."""
    t = pd.to_datetime(df[TIME])
    lat1, lon1, lat2, lon2 = (np.radians(df[c].astype("float64")) for c in ("lat", "long", "merch_lat", "merch_long"))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    X = pd.DataFrame(
        {
            "log_amt": np.log1p(df[AMOUNT]),
            "hour": t.dt.hour,
            "dow": t.dt.dayofweek,
            "km_to_merchant": 6371.0 * 2 * np.arcsin(np.sqrt(a)),
            "log_city_pop": np.log1p(df["city_pop"]),
            "age": (t - pd.to_datetime(df["dob"])).dt.days / 365.25,
            "male": (df["gender"] == "M").astype(int),
        },
        index=df.index,
    )
    g = df.assign(_amt=df[AMOUNT]).groupby("cc_num")["_amt"]
    X["card_prior_n"] = g.cumcount()  # events before this one, because the frame is time-sorted
    prior_sum = g.cumsum() - df[AMOUNT]
    X["card_prior_mean"] = (prior_sum / X["card_prior_n"].replace(0, np.nan)).fillna(df[AMOUNT])
    X["amt_vs_card_mean"] = df[AMOUNT] / X["card_prior_mean"].clip(lower=1.0)
    return pd.concat([X, pd.get_dummies(df["category"], prefix="cat", dtype=int)], axis=1)


def score_holdout(df: pd.DataFrame, train_frac: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Train on the first ``train_frac`` of events by time; return the later rows with a ``score`` column."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    df = df.assign(**{TIME: pd.to_datetime(df[TIME])}).sort_values(TIME, kind="stable").reset_index(drop=True)
    X = sparkov_features(df)
    cut = int(len(df) * train_frac)
    for half, labels in (("train (first)", df[LABEL].iloc[:cut]), ("holdout (second)", df[LABEL].iloc[cut:])):
        n_fraud = int((labels == 1).sum())
        if n_fraud == 0 or n_fraud == len(labels):
            raise ValueError(f"the {half} half needs both fraud and non-fraud rows: it has {len(labels)} rows, {n_fraud} fraud")
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=seed)
    model.fit(X.iloc[:cut], df[LABEL].iloc[:cut])
    out = df.iloc[cut:][[TIME, AMOUNT, LABEL]].rename(columns={TIME: "event_time", AMOUNT: "amount"})
    out["score"] = model.predict_proba(X.iloc[cut:])[:, 1]
    return out.reset_index(drop=True)


def main() -> None:
    from fraudkernel.audit import audit_file

    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="a Sparkov CSV (fraudTrain.csv, fraudTest.csv) or a Sparkov generator output folder")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--max-rows", type=int, default=400_000)
    args = ap.parse_args()
    df = load_sparkov(args.csv)
    df = df.assign(**{TIME: pd.to_datetime(df[TIME])}).sort_values(TIME, kind="stable").head(args.max_rows)
    scored = score_holdout(df)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scored_path = out / "sparkov_scored.parquet"
    scored.to_parquet(scored_path, index=False)
    res = audit_file(scored_path, out / "sparkov_audit.html")
    (out / "sparkov_audit.json").write_text(json.dumps(res, indent=2))
    print(out / "sparkov_audit.html", res["summary"]["rows"], "rows,", res["summary"]["fraud"], "fraud")


if __name__ == "__main__":
    main()
