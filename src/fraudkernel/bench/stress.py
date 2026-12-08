"""Synthetic adversarial evasion stress-testing for fraud detectors.

Evaluates how much a detector's recall degrades when synthetic fraud events are transformed to evade detection on
simulated data (smurfing below amount caps, fresh device/IP rotation, amount mimicry, velocity pacing and worsening
label-arrival lag). Strictly for benchmarking detector robustness on synthetic worlds.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS
from ..detectors import BaseDetector, build_score_view, build_train_view, check_requirements, get
from ..eval import metrics as M
from ..eval.splits import honest_split
from ..features import build_features
from ..features.schema import to_seconds
from ..sim import make

__all__ = [
    "ATTACK_NAMES",
    "StressReport",
    "StressRow",
    "apply_evasion_transform",
    "evasion_stress_test",
]

ATTACK_NAMES: tuple[str, ...] = (
    "smurfing_split",
    "entity_rotation",
    "amount_mimicry",
    "velocity_pacing",
    "label_delay_shock",
)


@dataclass(frozen=True)
class StressRow:
    """Measured detector resilience under one synthetic evasion transform."""

    attack: str
    clean_recall: float
    evaded_recall: float
    recall_drop: float
    recall_retention: float
    clean_dollar_recall: float
    evaded_dollar_recall: float
    dollar_recall_drop: float
    clean_pr_auc: float
    evaded_pr_auc: float
    test_fraud: int

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dict representation."""
        return {
            "attack": self.attack,
            "clean_recall": self.clean_recall,
            "evaded_recall": self.evaded_recall,
            "recall_drop": self.recall_drop,
            "recall_retention": self.recall_retention,
            "clean_dollar_recall": self.clean_dollar_recall,
            "evaded_dollar_recall": self.evaded_dollar_recall,
            "dollar_recall_drop": self.dollar_recall_drop,
            "clean_pr_auc": self.clean_pr_auc,
            "evaded_pr_auc": self.evaded_pr_auc,
            "test_fraud": self.test_fraud,
        }


@dataclass(frozen=True)
class StressReport:
    """Full evasion stress-test report for one detector on one synthetic world."""

    detector: str
    scenario: str
    seed: int
    budget: float
    n_events: int
    rows: tuple[StressRow, ...]

    @property
    def worst_drop(self) -> float:
        """Largest recall drop across evaluated evasion transforms (0.0 when empty)."""
        vals = [r.recall_drop for r in self.rows if np.isfinite(r.recall_drop)]
        return float(max(vals)) if vals else 0.0

    def to_frame(self) -> pd.DataFrame:
        """Return one row per synthetic evasion transform as a DataFrame."""
        return pd.DataFrame([r.to_dict() for r in self.rows])

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready summary dict."""
        return {
            "detector": self.detector,
            "scenario": self.scenario,
            "seed": self.seed,
            "budget": self.budget,
            "n_events": self.n_events,
            "worst_drop": self.worst_drop,
            "rows": [r.to_dict() for r in self.rows],
        }


def apply_evasion_transform(
    events: pd.DataFrame,
    attack: str,
    *,
    seed: int = 0,
    cutoff: float | None = None,
) -> pd.DataFrame:
    """Return a copy of synthetic ``events`` transformed to evade a detector on synthetic data.

    Only fraud rows (``is_fraud == 1``) are modified:
    - Test-time transforms (``smurfing_split``, ``entity_rotation``, ``amount_mimicry``, ``velocity_pacing``) modify
      only rows with ``event_time >= cutoff`` (or all fraud rows when ``cutoff is None``), leaving training history
      untouched.
    - ``label_delay_shock`` multiplies pre-cutoff fraud label arrival lag ``(label_time - event_time)`` by ``3.0x`` to
      simulate worsening dispute/chargeback maturity delays.
    """
    if attack not in ATTACK_NAMES:
        raise ValueError(f"unknown attack {attack!r}; choose from {list(ATTACK_NAMES)}")
    df = events.copy()
    if len(df) == 0:
        return df

    rng = np.random.default_rng(seed)
    t = to_seconds(df["event_time"])
    is_fraud = df["is_fraud"].to_numpy(dtype=int) == 1
    post = np.ones(len(df), dtype=bool) if cutoff is None else (t >= cutoff)
    target = is_fraud & post
    legit = ~is_fraud

    if attack == "smurfing_split":
        if target.any() and legit.any():
            amt = df["amount"].to_numpy("float64", copy=True)
            cap = float(np.quantile(amt[legit], 0.50))
            cap = max(cap, 10.0)
            high = target & (amt > cap)
            if high.any():
                scales = rng.uniform(0.20, 0.45, int(high.sum()))
                amt[high] = np.round(np.minimum(amt[high] * scales, cap * 0.95), 2)
                df["amount"] = amt
                if "loss_usd" in df.columns:
                    loss = df["loss_usd"].to_numpy("float64", copy=True)
                    orig_amt = events["amount"].to_numpy("float64")
                    ratio = np.where(orig_amt > 0, amt / np.maximum(orig_amt, 1e-9), 1.0)
                    loss[high] = np.round(loss[high] * ratio[high], 2)
                    df["loss_usd"] = loss

    elif attack == "entity_rotation":
        if target.any():
            n_t = int(target.sum())
            for col in ("device_id", "ip_id"):
                if col in df.columns:
                    arr = df[col].to_numpy("int64", copy=True)
                    base = int(arr.max(initial=0)) + 10_000
                    arr[target] = base + np.arange(n_t, dtype="int64")
                    df[col] = arr

    elif attack == "amount_mimicry":
        if target.any() and legit.any():
            amt = df["amount"].to_numpy("float64", copy=True)
            legit_amt = amt[legit]
            amt[target] = legit_amt[rng.integers(0, legit_amt.size, int(target.sum()))]
            df["amount"] = amt

    elif attack == "velocity_pacing":
        if target.any():
            t_new = t.copy()
            t_max = float(t.max())
            t_idx = np.flatnonzero(target)
            if "case_id" in df.columns:
                grp = df["case_id"].to_numpy("int64")[t_idx]
                fallback = np.arange(t_idx.size, dtype="int64") + int(grp.max(initial=0)) + 1
                grp = np.where(grp >= 0, grp, fallback)
            else:
                grp = df["account_id"].to_numpy("int64")[t_idx]
            order = np.lexsort((t_new[t_idx], grp))
            s_idx = t_idx[order]
            s_grp = grp[order]
            starts = np.flatnonzero(np.r_[True, s_grp[1:] != s_grp[:-1]])
            first_t = np.repeat(t_new[s_idx[starts]], np.diff(np.r_[starts, s_idx.size]))
            stretched = first_t + 4.0 * (t_new[s_idx] - first_t)
            t_new[s_idx] = np.minimum(stretched, t_max)
            if isinstance(df["event_time"].dtype, pd.DatetimeTZDtype):
                df["event_time"] = pd.to_datetime(t_new, unit="s", utc=True).tz_convert(df["event_time"].dt.tz)
            elif pd.api.types.is_datetime64_any_dtype(df["event_time"]):
                df["event_time"] = pd.to_datetime(t_new, unit="s")
            else:
                df["event_time"] = t_new
            df = df.sort_values("event_time", kind="stable").reset_index(drop=True)

    elif attack == "label_delay_shock":
        if "label_time" in df.columns:
            pre_fraud = is_fraud & (np.ones(len(df), dtype=bool) if cutoff is None else (t < cutoff))
            not_na = df["label_time"].notna().to_numpy()
            lt = np.where(not_na, to_seconds(df["label_time"]), np.nan)
            has_lt = pre_fraud & not_na & np.isfinite(lt)
            if has_lt.any():
                lag = np.maximum(lt[has_lt] - t[has_lt], 0.0)
                shifted = t[has_lt] + 3.0 * lag
                if isinstance(df["label_time"].dtype, pd.DatetimeTZDtype):
                    out_ts = df["label_time"].copy()
                    out_ts.iloc[np.flatnonzero(has_lt)] = pd.to_datetime(shifted, unit="s", utc=True).tz_convert(
                        df["label_time"].dt.tz
                    )
                    df["label_time"] = out_ts
                elif pd.api.types.is_datetime64_any_dtype(df["label_time"]):
                    out_ts = df["label_time"].copy()
                    out_ts.iloc[np.flatnonzero(has_lt)] = pd.to_datetime(shifted, unit="s")
                    df["label_time"] = out_ts
                else:
                    lt_new = lt.copy()
                    lt_new[has_lt] = shifted
                    df["label_time"] = lt_new

    return df


def _resolve_detector(detector: BaseDetector | str) -> BaseDetector:
    return get(detector) if isinstance(detector, str) else detector


def _clone_detector(detector: BaseDetector | str, template: BaseDetector) -> BaseDetector:
    if isinstance(detector, str):
        return get(detector)
    try:
        return get(template.name, **template.get_params())
    except (KeyError, TypeError):
        return copy.deepcopy(template)


def _views_from_frame(
    df: pd.DataFrame,
    split: Any,
    detector: BaseDetector,
    *,
    include_raw: bool,
    use_labels: bool,
) -> tuple[Any, Any]:
    req = detector.requires
    check_requirements(req)
    cols = ["event_id", *FEATURE_COLUMNS]
    train_df = df.iloc[split.train_idx][cols].copy().reset_index(drop=True)
    train_df["label_as_of"] = split.y_train
    test_df = df.iloc[split.test_idx][cols].copy().reset_index(drop=True)
    stream = df[cols].reset_index(drop=True)
    if req.features:
        X_all = build_features(df, include_raw=include_raw, use_labels=use_labels)
        X_tr = X_all.iloc[split.train_idx].reset_index(drop=True)
        X_te = X_all.iloc[split.test_idx].reset_index(drop=True)
    else:
        X_tr = X_te = None
    return (
        build_train_view(train_df, req, X=X_tr, cutoff=float(split.cutoff or 0.0)),
        build_score_view(test_df, req, X=X_te, history=stream),
    )


def _eval_scores(df_te: pd.DataFrame, y_te: np.ndarray, scores: np.ndarray, budget: float) -> tuple[float, float, float]:
    w_col = "loss_usd" if "loss_usd" in df_te.columns else "amount"
    rec = M.recall_at_budget(y_te, scores, budget)
    drec = M.dollar_recall(y_te, scores, df_te[w_col].to_numpy("float64"), budget)
    prauc = M.pr_auc(y_te, scores)
    return rec, drec, prauc


def evasion_stress_test(
    detector: BaseDetector | str,
    events: pd.DataFrame | str,
    *,
    seed: int = 0,
    attacks: Sequence[str] | None = None,
    budget: float = 0.01,
    train_frac: float = 0.6,
    n_events: int = 20_000,
    include_raw: bool = True,
    use_labels: bool = True,
) -> StressReport:
    """Measure how much a detector degrades under synthetic evasion transforms on simulated events.

    ``detector`` may be a :class:`BaseDetector` instance or a registered detector name. ``events`` may be a simulated
    DataFrame or a scenario name (passed to :func:`fraudkernel.sim.make`). Returns a :class:`StressReport` comparing
    honest-split clean performance against each synthetic evasion transform.
    """
    chosen = tuple(ATTACK_NAMES if attacks is None else attacks)
    bad = [a for a in chosen if a not in ATTACK_NAMES]
    if bad:
        raise ValueError(f"unknown attack(s) {bad}; choose from {list(ATTACK_NAMES)}")
    if not 0 < budget <= 1:
        raise ValueError("budget must be in (0, 1]")

    if isinstance(events, str):
        scenario_name = events
        df = make(events, seed=seed, n_events=n_events)
    else:
        scenario_name = str(events.attrs.get("scenario", "custom"))
        df = events.reset_index(drop=True)

    unfitted_template = _resolve_detector(detector)
    clean_det = _clone_detector(detector, unfitted_template)
    base_split = honest_split(df, train_frac=train_frac)
    cutoff = float(base_split.cutoff or 0.0)

    train_v, score_v = _views_from_frame(df, base_split, clean_det, include_raw=include_raw, use_labels=use_labels)
    clean_det.fit(train_v)
    clean_scores = np.asarray(clean_det.score(score_v), dtype="float64")
    df_te_clean = df.iloc[base_split.test_idx]
    clean_rec, clean_drec, clean_prauc = _eval_scores(df_te_clean, base_split.y_test, clean_scores, budget)

    rows: list[StressRow] = []
    for k, attack in enumerate(chosen):
        mod_df = apply_evasion_transform(df, attack, seed=seed + 101 * (k + 1), cutoff=cutoff)
        mod_split = honest_split(mod_df, cutoff=cutoff)
        if attack == "label_delay_shock":
            shock_det = _clone_detector(detector, unfitted_template)
            tr_m, sc_m = _views_from_frame(mod_df, mod_split, shock_det, include_raw=include_raw, use_labels=use_labels)
            shock_det.fit(tr_m)
            ev_scores = np.asarray(shock_det.score(sc_m), dtype="float64")
        else:
            _, sc_m = _views_from_frame(mod_df, mod_split, clean_det, include_raw=include_raw, use_labels=use_labels)
            ev_scores = np.asarray(clean_det.score(sc_m), dtype="float64")

        df_te_mod = mod_df.iloc[mod_split.test_idx]
        ev_rec, ev_drec, ev_prauc = _eval_scores(df_te_mod, mod_split.y_test, ev_scores, budget)
        drop = clean_rec - ev_rec if np.isfinite(clean_rec) and np.isfinite(ev_rec) else float("nan")
        retention = (
            ev_rec / clean_rec
            if np.isfinite(clean_rec) and np.isfinite(ev_rec) and clean_rec > 0
            else (1.0 if clean_rec == 0 and ev_rec == 0 else float("nan"))
        )
        ddrop = clean_drec - ev_drec if np.isfinite(clean_drec) and np.isfinite(ev_drec) else float("nan")
        rows.append(
            StressRow(
                attack=attack,
                clean_recall=clean_rec,
                evaded_recall=ev_rec,
                recall_drop=drop,
                recall_retention=retention,
                clean_dollar_recall=clean_drec,
                evaded_dollar_recall=ev_drec,
                dollar_recall_drop=ddrop,
                clean_pr_auc=clean_prauc,
                evaded_pr_auc=ev_prauc,
                test_fraud=int(mod_split.y_test.sum()),
            )
        )

    return StressReport(
        detector=clean_det.name,
        scenario=scenario_name,
        seed=int(seed),
        budget=float(budget),
        n_events=len(df),
        rows=tuple(rows),
    )
