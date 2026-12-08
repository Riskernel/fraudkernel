"""``fk-bench-v1``: a frozen benchmark task, so two people can report the same number for the same model.

The spec is fixed: scenarios, seeds, event count, split, alert budget, label view and metrics. Change any of it and the
version string changes, so a score is always tied to a spec. There is no leaderboard; this is a yardstick.
``fk-bench-v0`` (100,000 events, 5 seeds, no label stream) is superseded: a test window held 2 to 6 fraud cases, so
case recall read 1.000 for every model and two models could not be told apart. v1 has at least 30 fraud cases in every
scenario's test window (``test_cases`` is reported with every score and recorded in ``results/bench_v1.md``) and 10 seeds.

    task = bench.load("cnp_card_testing", seed=0)        # task.train (labels as of the cutoff), task.test (no truth)
    X_train, X_test = task.features(include_raw=True)    # the repo's own point-in-time features, label stream included
    scores = my_model(task.train, task.test)             # one score per test row, higher = riskier
    bench.score("cnp_card_testing", 0, scores)           # recall@1%, dollar recall (loss_usd), PR-AUC, case recall, CIs

``train`` and ``test`` hold only observable columns (:data:`fraudkernel.FEATURE_COLUMNS` plus ``event_id``). ``train`` has a
``label_as_of`` column: the label a team could see at the cutoff, with unarrived labels counted as legitimate (the
``honest_time`` protocol). ``test`` has no label and no truth column. ``task.labels`` holds the labels that had
arrived by the cutoff,
``(event_id, label, label_time)``; none of them belongs to a test row (a test row's own label arrives after it happens), so
a plain ``event_id`` join of ``task.labels`` onto ``task.test`` returns nothing. ``task.label_stream`` is the whole label
feed through the end of the world, which is what a production feature store sees during the test window. It does contain
the label of every test row that ever gets one, so never join it to the row it labels (worth about 0.87 recall@1% on
``ato_payout_change``); use ``task.labels_before(t)`` or ``task.attach_labels(rows)``, which apply the arrival-time rule
(a label may be used only for events later than its ``label_time``, as ``build_features`` does). ``task.stream`` is every
observable event of the world (a feature store sees the whole stream, not only the rows scored).

This is an honour-system yardstick: the simulator is open and deterministic, so ``fraudkernel.make(scenario, seed)``
returns the truth, which is exactly what ``score()`` joins to. Do not train on it. Identifiers are fair game as identities
(a taken-over account or device recurs across the cutoff, as a blocklist would see it), not as ordinal values: their numbers
carry no order by construction (a seeded permutation, ``fraudkernel.sim.core._permute_ids``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS
from ..eval import metrics as M
from ..eval.cases import case_recall, dollars_prevented_before_exit
from ..eval.splits import same_test_splits
from ..eval.stats import bootstrap_ci
from ..features.schema import to_seconds
from ..sim import make

VERSION = "fk-bench-v1"
SPEC: dict[str, Any] = {
    "version": VERSION,
    "scenarios": ("cnp_card_testing", "app_scam_mules", "ato_payout_change", "promo_abuse"),
    "seeds": tuple(range(10)),
    "n_events": 2_000_000,
    "min_test_cases": 30,  # every scenario and seed has at least this many whole fraud cases in the test window
    "train_frac": 0.6,  # cutoff = this quantile of event time; train = the past, test = a random half of the rest
    "test_share": 0.5,
    "budget": 0.01,  # share of test rows the queue can review
    "label_view": "labels as known at the cutoff; unarrived labels look legitimate (honest_time)",
    "metrics": ("recall_at_budget", "dollar_recall", "pr_auc", "case_recall"),
    "dollar_weight": "loss_usd",
    "test_unit": "whole fraud cases (case_id); legitimate events sampled one by one; cases that began before the cutoff are not tested",  # noqa: E501
    "ci": "95% percentile bootstrap, 200 resamples, whole fraud cases and whole accounts resampled",
}


@dataclass(frozen=True)
class BenchTask:
    """One scenario and seed of the benchmark: observable training and test frames."""

    scenario: str
    seed: int
    train: pd.DataFrame  # observable columns + label_as_of (0/1)
    test: pd.DataFrame  # observable columns only; row order is the order scores must come back in
    cutoff: float
    labels: pd.DataFrame  # labels that had arrived by the cutoff: event_id, label (observed), label_time
    label_stream: pd.DataFrame  # every label that ever arrives (includes test rows' own labels: join with the arrival rule)
    stream: pd.DataFrame  # every observable event of the world, in time order (what a feature store sees)

    @property
    def frame(self) -> pd.DataFrame:
        """The whole stream with ``observed_label`` and ``label_time`` merged in, ready for ``build_features``."""
        lab = self.label_stream.set_index("event_id")
        f = self.stream.copy()
        f["observed_label"] = f["event_id"].map(lab["label"])
        f["label_time"] = f["event_id"].map(lab["label_time"])
        return f

    def labels_before(self, t: Any) -> pd.DataFrame:
        """Labels from the stream that had arrived strictly before ``t``: the only ones a system could use at time ``t``."""
        ts = to_seconds(self.label_stream["label_time"])
        return self.label_stream.loc[ts < float(to_seconds(pd.Series([t]))[0])].reset_index(drop=True)

    def attach_labels(self, rows: pd.DataFrame) -> pd.Series:
        """What each row of ``rows`` (needs ``event_id`` and ``event_time``) could have known about itself: its own label if
        it arrived strictly before the row's ``event_time``, else NaN. A label arrives after its event, so for real rows this
        is always NaN. It is the safe way to join labels onto rows; the plain ``event_id`` join of the stream is a leak."""
        lab = self.label_stream.set_index("event_id")
        arrive = to_seconds(rows["event_id"].map(lab["label_time"]))
        known = arrive < to_seconds(rows["event_time"])
        return pd.Series(np.where(known, rows["event_id"].map(lab["label"]), np.nan), index=rows.index, name="label_known")

    def features(self, **kwargs: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Point-in-time features (``build_features`` with the label stream) for the train rows and the test rows."""
        from ..features import build_features

        f = self.frame
        X = build_features(f, **kwargs)
        X.index = pd.Index(f["event_id"].to_numpy())
        return X.loc[self.train["event_id"].to_numpy()].reset_index(drop=True), X.loc[
            self.test["event_id"].to_numpy()
        ].reset_index(drop=True)


@lru_cache(maxsize=2)
def _world(scenario: str, seed: int, n_events: int | None) -> tuple[pd.DataFrame, Any]:
    if scenario not in SPEC["scenarios"]:
        raise ValueError(f"unknown benchmark scenario {scenario!r}; choose from {list(SPEC['scenarios'])}")
    df = make(scenario, seed=seed, n_events=n_events or SPEC["n_events"])
    sp = same_test_splits(df, train_frac=SPEC["train_frac"], test_share=SPEC["test_share"], seed=seed)["honest_time"]
    return df, sp


def load(scenario: str, seed: int = 0, *, n_events: int | None = None) -> BenchTask:
    """Build the task. ``n_events`` is for tests and smoke runs only: scores on a changed size are not comparable."""
    df, sp = _world(scenario, seed, n_events)
    cols = ["event_id", *FEATURE_COLUMNS]
    train = df.iloc[sp.train_idx][cols].copy()
    train["label_as_of"] = sp.y_train
    test = df.iloc[sp.test_idx][cols].copy()
    arrived = df["label_time"].notna() & df["observed_label"].notna()
    label_stream = pd.DataFrame(
        {
            "event_id": df.loc[arrived, "event_id"].to_numpy(),
            "label": df.loc[arrived, "observed_label"].to_numpy().astype(int),
            "label_time": df.loc[arrived, "label_time"].to_numpy(),
        }
    )
    known = to_seconds(label_stream["label_time"]) <= float(sp.cutoff or 0.0)
    labels = label_stream[known].reset_index(drop=True)  # nothing here belongs to a test row: those labels arrive later
    stream = df[cols].reset_index(drop=True)
    return BenchTask(
        scenario,
        seed,
        train.reset_index(drop=True),
        test.reset_index(drop=True),
        float(sp.cutoff or 0.0),
        labels,
        label_stream,
        stream,
    )


def cluster_ids(d_te: pd.DataFrame) -> np.ndarray:
    """Bootstrap cluster per test row: the fraud case, or the account for legitimate rows (shared by v1 and v2 scoring)."""
    return np.where(d_te["case_id"].to_numpy() >= 0, d_te["case_id"].to_numpy(), 10**9 + d_te["account_id"].to_numpy())


def score(
    scenario: str,
    seed: int,
    scores: Sequence[float] | pd.Series | pd.DataFrame,
    *,
    n_events: int | None = None,
    ci: bool = True,
    n_boot: int = 200,
) -> dict[str, Any]:
    """Score a model on one task. ``scores`` is one value per ``task.test`` row, or a frame with ``event_id`` and ``score``.

    Returns each metric with a bootstrap interval that resamples whole fraud cases and accounts, plus ``test_fraud`` and
    ``test_cases`` so you can see how little data the interval rests on. ``ci=False`` skips the bootstrap (``lo`` and
    ``hi`` are NaN) for a fast loop; ``n_boot`` sets the number of resamples (200 in the frozen spec). The point estimates
    are the same either way.
    """
    df, sp = _world(scenario, seed, n_events)
    d_te = df.iloc[sp.test_idx]
    if isinstance(scores, pd.DataFrame):
        if not {"event_id", "score"} <= set(scores.columns):
            raise ValueError("a score frame needs 'event_id' and 'score' columns")
        s = pd.Series(scores["score"].to_numpy("float64"), index=scores["event_id"].to_numpy())
        if not set(d_te["event_id"]) <= set(s.index):
            raise ValueError("score frame is missing test event_ids")
        arr = s.loc[d_te["event_id"].to_numpy()].to_numpy()
    else:
        arr = np.asarray(scores, dtype="float64")
    if arr.shape[0] != len(d_te):
        raise ValueError(f"expected {len(d_te)} scores (one per test row), got {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise ValueError("scores must be finite")
    y = sp.y_test
    b = float(SPEC["budget"])
    loss = d_te["loss_usd"].to_numpy("float64")
    cluster = cluster_ids(d_te)
    case = d_te["case_id"].to_numpy()

    def cr(yy, ss, cc):
        m = M.alert_mask(ss, b)
        sub = pd.DataFrame({"case_id": cc, "event_time": np.arange(len(cc)), "loss_usd": 1.0, "amount": 1.0})
        return case_recall(sub[cc >= 0].reset_index(drop=True), m[cc >= 0]) if (cc >= 0).any() else float("nan")

    out: dict[str, Any] = {"version": VERSION, "scenario": scenario, "seed": seed, "test_rows": len(y), "test_fraud": int(y.sum()),  # noqa: E501
                           "test_cases": int(len(set(case[case >= 0].tolist())))}  # fmt: skip
    kw = {"n_boot": n_boot if ci else 0, "seed": seed, "cluster": cluster}
    out["recall_at_budget"] = bootstrap_ci(lambda yy, ss: M.recall_at_budget(yy, ss, b), y, arr, **kw)
    out["dollar_recall"] = bootstrap_ci(lambda yy, ss, ll: M.dollar_recall(yy, ss, ll, b), y, arr, loss, **kw)
    out["pr_auc"] = bootstrap_ci(M.pr_auc, y, arr, **kw)
    out["case_recall"] = bootstrap_ci(cr, y, arr, case, **kw)
    alerts = M.alert_mask(arr, b)
    out["dollars_stoppable"] = dollars_prevented_before_exit(d_te, alerts)
    return out


def evaluate(
    fit_score: Callable[[pd.DataFrame, pd.DataFrame], Sequence[float]],
    scenarios: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Run ``fit_score(train, test) -> scores`` over the spec's scenarios and seeds; one row per task with the point estimates."""
    rows = []
    for sc in scenarios or SPEC["scenarios"]:
        for sd in seeds or SPEC["seeds"]:
            task = load(sc, sd)
            r = score(sc, sd, fit_score(task.train, task.test))
            rows.append(
                {
                    "scenario": sc,
                    "seed": sd,
                    **{k: r[k]["estimate"] for k in SPEC["metrics"]},
                    "test_fraud": r["test_fraud"],
                    "test_cases": r["test_cases"],
                }
            )
    return pd.DataFrame(rows)


def spec() -> Mapping[str, Any]:
    """The frozen task definition."""
    return SPEC


from .stress import (  # noqa: E402
    ATTACK_NAMES,
    StressReport,
    StressRow,
    apply_evasion_transform,
    evasion_stress_test,
)

__all__ = [
    "ATTACK_NAMES",
    "SPEC",
    "VERSION",
    "BenchTask",
    "StressReport",
    "StressRow",
    "apply_evasion_transform",
    "cluster_ids",
    "evaluate",
    "evasion_stress_test",
    "load",
    "score",
    "spec",
]
