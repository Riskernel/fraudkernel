"""The config runner: an :class:`~fraudkernel.schema.ExperimentConfig` in, a :class:`~fraudkernel.schema.ResultRecord` out.

Per scenario and seed the runner loads the benchmark task, builds the detector's views (the leakage check runs first, before
any world is built), fits on the train view, scores the test view, and measures:

- the four v1 statistics through :func:`fraudkernel.bench.score`, the same code path as every v1 number, so they are identical;
- the v2 extras through :func:`fraudkernel.bench.v2.extra_metrics`;
- the scoring time of single events and the fit time (the separate timing block of the record).

The deterministic part of the record (everything except ``timing``) is the same text for the same config, code and libraries.
"""

from __future__ import annotations

import platform
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..detectors import BaseDetector, LeakageError, ScoreView, build_views, check_requirements, get
from ..eval import metrics as M
from ..schema import ExperimentConfig, ResultRecord, SchemaError
from ..schema.models import (
    TIMING_METRICS,
    V1_METRICS,
    CodeRecord,
    DatasetRecord,
    DetectorRecord,
    EnvironmentRecord,
    MetricValue,
    RowRecord,
    SummaryValue,
    TimingRow,
)
from . import SPEC as V1_SPEC
from . import load, v2
from . import score as v1_score

__all__ = ["LeakageError", "run_config"]

_NAN = float("nan")


def _make_detector(cfg: ExperimentConfig) -> BaseDetector:
    """Build the configured detector and refuse it up front when its requirements would leak the label."""
    try:
        det = get(cfg.detector.name, **cfg.detector.params)
    except KeyError as exc:
        raise SchemaError(str(exc.args[0])) from exc
    except TypeError as exc:
        raise SchemaError(f"detector {cfg.detector.name!r} rejected its params {cfg.detector.params}: {exc}") from exc
    check_requirements(det.requires)  # LeakageError before any data exists
    return det


def _effective(
    cfg: ExperimentConfig, scenarios: Sequence[str] | None, seeds: Sequence[int] | None, n_events: int | None
) -> ExperimentConfig:
    """The config with command-line overrides applied and re-validated (so the recorded hash is of what actually ran)."""
    data = cfg.model_dump(mode="json")
    if scenarios:
        data["scenarios"] = list(scenarios)
    if seeds:
        data["seeds"] = list(seeds)
    if n_events:
        data["n_events"] = int(n_events)
    return ExperimentConfig.model_validate(data)


def _sub_view(view: ScoreView, rows: np.ndarray) -> ScoreView:
    return ScoreView(
        events=view.events.iloc[rows].reset_index(drop=True),
        X=None if view.X is None else view.X.iloc[rows].reset_index(drop=True),
    )


def _metric_value(d: dict[str, Any]) -> MetricValue:
    """Build a MetricValue from a metric dict whose n_valid may arrive as a float."""
    return MetricValue(estimate=d.get("estimate"), lo=d.get("lo"), hi=d.get("hi"), n_valid=int(d.get("n_valid", 0)))


def _time_scoring(det: BaseDetector, view: ScoreView, n_events: int) -> dict[str, float]:
    def score_one_row(row: pd.DataFrame) -> np.ndarray:
        i = int(np.asarray(row.index)[0])  # the events frame has a 0..n-1 index, so the label is the position
        X = None if view.X is None else view.X.iloc[[i]].reset_index(drop=True)
        return np.asarray(det.score(ScoreView(events=row.reset_index(drop=True), X=X)))

    return M.per_event_scoring_time(score_one_row, view.events, n_events=n_events)


def _run_task(cfg_json: str, scenario: str, seed: int) -> dict[str, Any]:
    """One scenario and seed. Takes and returns plain data so it can run in a worker process."""
    cfg = ExperimentConfig.model_validate_json(cfg_json)
    det = _make_detector(cfg)
    task = load(scenario, seed, n_events=cfg.n_events)
    train_v, score_v = build_views(task, det.requires, include_raw=cfg.features.include_raw, use_labels=cfg.features.use_labels)
    t0 = time.perf_counter()
    det.fit(train_v)
    fit_seconds = time.perf_counter() - t0
    arr = np.asarray(det.score(score_v), dtype="float64")
    r = v1_score(scenario, seed, pd.Series(arr), n_events=cfg.n_events, n_boot=cfg.ci.n_boot)

    metrics: dict[str, dict[str, float]] = {m: r[m] for m in cfg.metrics if m in V1_METRICS}
    explains = type(det).explain is not BaseDetector.explain  # the detector overrides explain
    extra_kw: dict[str, Any] = {}
    if explains:

        def explain(rows: np.ndarray) -> list[list[Any]]:
            return det.explain(_sub_view(score_v, rows), top_k=3)

        def stability(rows: np.ndarray) -> float:
            sub = _sub_view(score_v, rows)
            if sub.X is not None:
                return M.reason_code_stability(
                    lambda Xp: det.explain(ScoreView(events=sub.events, X=Xp), top_k=3), sub.X, seed=seed
                )
            return M.reason_code_stability(lambda Ep: det.explain(ScoreView(events=Ep, X=None), top_k=3), sub.events, seed=seed)

        extra_kw = {"explain": explain, "explain_stability": stability}
    metrics.update(
        v2.extra_metrics(scenario, seed, arr, metrics=cfg.metrics, n_events=cfg.n_events, n_boot=cfg.ci.n_boot, **extra_kw)
    )
    timing = {"score_median_us": _NAN, "score_p99_us": _NAN}
    if any(m in TIMING_METRICS for m in cfg.metrics):
        t = _time_scoring(det, score_v, cfg.latency.n_events)
        timing = {"score_median_us": t["median_us"], "score_p99_us": t["p99_us"]}
    row = RowRecord(
        scenario=scenario,
        seed=seed,
        metrics={m: _metric_value(metrics[m]) for m in cfg.metrics if m in metrics},
        test_rows=int(r["test_rows"]),
        test_fraud=int(r["test_fraud"]),
        test_cases=int(r["test_cases"]),
    )
    trow = TimingRow(scenario=scenario, seed=seed, fit_seconds=fit_seconds, **timing)
    return {"row": row.model_dump(mode="json"), "timing": trow.model_dump(mode="json"), "version": det.version}


def _summary(rows: list[RowRecord], metrics: Sequence[str], n_boot: int) -> dict[str, dict[str, SummaryValue]]:
    """Per scenario and metric: mean and sd over seeds, with a percentile bootstrap interval of the mean over seeds."""
    out: dict[str, dict[str, SummaryValue]] = {}
    for sc in dict.fromkeys(r.scenario for r in rows):
        out[sc] = {}
        for m in metrics:
            vals = np.array(
                [
                    r.metrics[m].estimate
                    for r in rows
                    if r.scenario == sc and m in r.metrics and r.metrics[m].estimate is not None
                ],
                dtype="float64",
            )
            if vals.size == 0:
                out[sc][m] = SummaryValue()
                continue
            lo = hi = _NAN
            if vals.size > 1:
                idx = np.random.default_rng(0).integers(0, vals.size, size=(n_boot, vals.size))
                lo, hi = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])
            out[sc][m] = SummaryValue(
                mean=float(vals.mean()), sd=float(vals.std(ddof=1)) if vals.size > 1 else None, lo=float(lo), hi=float(hi)
            )
    return out


def _git_sha() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = r.stdout.strip()
    return sha if r.returncode == 0 and len(sha) == 40 else None


def _environment() -> EnvironmentRecord:
    import sklearn

    try:
        import lightgbm

        lgb: str | None = lightgbm.__version__
    except ImportError:
        lgb = None
    return EnvironmentRecord(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        lightgbm=lgb,
    )


def run_config(
    cfg: ExperimentConfig,
    *,
    scenarios: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    n_events: int | None = None,
    workers: int = 1,
) -> ResultRecord:
    """Run an experiment config and return its :class:`ResultRecord`.

    ``scenarios``, ``seeds`` and ``n_events`` override the config (the recorded hash is of the config that ran).
    Raises :class:`LeakageError` when the detector's requirements name a truth, label-process or unknown column, and
    :class:`~fraudkernel.schema.SchemaError` for a config the runner cannot honour (unknown detector or scenario, a feature kind
    other than ``pit``). Both are checked before any world is built.
    """
    cfg = _effective(cfg, scenarios, seeds, n_events)
    det = _make_detector(cfg)
    spec = v2.SPEC if cfg.benchmark == v2.VERSION else V1_SPEC
    bad = [s for s in cfg.scenarios if s not in spec["scenarios"]]
    if bad:
        raise SchemaError(f"unknown {cfg.benchmark} scenario(s) {bad}; choose from {list(spec['scenarios'])}")
    if cfg.features.kind != "pit":
        raise SchemaError(f"features.kind {cfg.features.kind!r} is not supported by the runner yet; use 'pit'")
    jobs = [(sc, sd) for sc in cfg.scenarios for sd in cfg.seeds]
    cfg_json = cfg.canonical_json()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(_run_task, [cfg_json] * len(jobs), [j[0] for j in jobs], [j[1] for j in jobs]))
    else:
        done = [_run_task(cfg_json, sc, sd) for sc, sd in jobs]
    rows = [RowRecord.model_validate(d["row"]) for d in done]
    stat_metrics = [m for m in cfg.metrics if m not in TIMING_METRICS]
    return ResultRecord(
        benchmark=cfg.benchmark,
        config_name=cfg.name,
        config_sha256=cfg.sha256(),
        detector=DetectorRecord(
            name=cfg.detector.name,
            params=cfg.detector.params,
            version=str(done[0]["version"] if done else det.version),
        ),
        dataset=DatasetRecord(
            kind="sim",
            scenarios=cfg.scenarios,
            n_events=cfg.n_events,
            seeds=cfg.seeds,
            full_spec=(
                cfg.scenarios == list(spec["scenarios"]) and cfg.seeds == list(spec["seeds"]) and cfg.n_events == spec["n_events"]
            ),
        ),
        rows=rows,
        summary=_summary(rows, stat_metrics, cfg.ci.n_boot),
        code=CodeRecord(fraudkernel_version=__version__, git_sha=_git_sha()),
        environment=_environment(),
        timing=[TimingRow.model_validate(d["timing"]) for d in done],
    )
