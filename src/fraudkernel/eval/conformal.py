"""Probability calibration under label delay and finite-sample conformal risk control.

Two production gaps motivate this module:

1. **Label-maturity bias.** When a model is calibrated on recent events whose chargebacks or reports have not finished
   arriving, observed positive rates understate eventual fraud risk by the label-arrival share ``m``.
   :class:`MaturityCalibrator` applies isotonic or Platt scaling and adjusts probabilities via exact one-sided
   missing-label inversion (``clip(p_obs / m, 0, 1)``), serialising to plain JSON (never pickle).
2. **Finite-sample error control.** Raw thresholds offer no statistical guarantee on false-positive rates.
   :class:`ConformalRiskController` implements split and Mondrian (group-conditional) conformal prediction over
   legitimate calibration scores, producing conformal p-values, prediction sets, and four-zone triage
   (``approve``, ``step_up``, ``review``, ``decline``) with finite-sample FPR upper bounds.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from fraudkernel.features.schema import to_seconds

__all__ = [
    "CalibrationMethod",
    "ConformalRiskController",
    "ConformalSummary",
    "MaturityCalibrator",
    "estimate_maturity_share",
]

CalibrationMethod = Literal["isotonic", "platt"]
_SECONDS_PER_DAY = 86_400.0
_MIN_MATURITY = 0.10


def _validate_scores_labels(y: ArrayLike, score: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    yb = np.asarray(y, dtype="float64")
    s = np.asarray(score, dtype="float64")
    if yb.ndim != 1 or s.ndim != 1 or yb.size == 0 or yb.shape != s.shape:
        raise ValueError("y and score must be non-empty 1D arrays of equal length")
    if not np.isfinite(s).all():
        raise ValueError("score must contain only finite values")
    if not np.isfinite(yb).all() or not set(np.unique(yb)).issubset({0.0, 1.0}):
        raise ValueError("y must contain only 0 and 1 values")
    return yb.astype(bool), s


def estimate_maturity_share(
    event_time: ArrayLike,
    label_time: ArrayLike,
    y_observed: ArrayLike,
    cutoff: Any,
    *,
    reference_frac: float = 0.5,
    min_maturity: float = _MIN_MATURITY,
) -> float:
    """Estimate the average label-arrival share at ``cutoff`` from observed arrival delays.

    Uses positive rows in the earliest ``reference_frac`` of the calibration time span as the empirical delay
    distribution (rows old enough for most reports to arrive), then evaluates the empirical delay CDF at each
    calibration row's age ``(cutoff - event_time)`` in days. Returns a value in ``[min_maturity, 1.0]``; returns
    ``1.0`` when too few positive delays are observed to estimate a curve reliably.
    """
    if not 0.0 < reference_frac <= 1.0:
        raise ValueError("reference_frac must be in (0, 1]")
    if not 0.0 < min_maturity <= 1.0:
        raise ValueError("min_maturity must be in (0, 1]")
    t = to_seconds(pd.Series(event_time))
    lt = to_seconds(pd.Series(label_time))
    y = np.asarray(y_observed, dtype="float64")
    if t.size == 0 or not (t.size == lt.size == y.size):
        raise ValueError("event_time, label_time and y_observed must be non-empty and the same length")
    cut = float(to_seconds(pd.Series([cutoff]))[0]) if not isinstance(cutoff, (int, float, np.number)) else float(cutoff)
    if not math.isfinite(cut):
        raise ValueError("cutoff must be finite")

    pre = t < cut
    if not pre.any():
        return 1.0
    t_pre = t[pre]
    lt_pre = lt[pre]
    y_pre = y[pre] == 1.0

    arrived = y_pre & np.isfinite(lt_pre) & (lt_pre <= cut)
    if int(arrived.sum()) < 5:
        return 1.0

    ref_cut = float(np.quantile(t_pre, reference_frac))
    ref_mask = arrived & (t_pre <= ref_cut)
    if int(ref_mask.sum()) < 5:
        ref_mask = arrived

    delays_days = np.maximum((lt_pre[ref_mask] - t_pre[ref_mask]) / _SECONDS_PER_DAY, 0.0)
    delays_sorted = np.sort(delays_days)
    ages_days = np.maximum((cut - t_pre) / _SECONDS_PER_DAY, 0.0)
    cdf = np.searchsorted(delays_sorted, ages_days, side="right").astype("float64") / float(delays_sorted.size)
    return float(np.clip(np.mean(cdf), min_maturity, 1.0))


class MaturityCalibrator:
    """Deterministic probability calibrator with optional label-maturity correction and JSON persistence.

    Maps arbitrary real-valued risk scores (higher = riskier) to calibrated probabilities in ``[0, 1]`` using either
    isotonic regression (``method="isotonic"``) or logistic Platt scaling (``method="platt"``). When ``maturity_share``
    (or ``event_time``, ``label_time`` and ``cutoff``) is supplied, observed probabilities are scaled by
    ``1 / maturity_share`` and clipped to ``[0, 1]`` so estimates reflect eventual rather than only already-arrived
    fraud labels. Never uses pickle: :meth:`to_dict` and :meth:`save` write plain JSON only.
    """

    def __init__(
        self,
        method: CalibrationMethod = "isotonic",
        *,
        min_maturity: float = _MIN_MATURITY,
    ) -> None:
        if method not in ("isotonic", "platt"):
            raise ValueError("method must be 'isotonic' or 'platt'")
        if not 0.0 < min_maturity <= 1.0:
            raise ValueError("min_maturity must be in (0, 1]")
        self.method: CalibrationMethod = method
        self.min_maturity = float(min_maturity)
        self.maturity_share: float = 1.0
        self._fitted: bool = False
        self._constant: float | None = None
        self._x_thresholds: np.ndarray | None = None
        self._y_thresholds: np.ndarray | None = None
        self._coef: float = 0.0
        self._intercept: float = 0.0

    def fit(
        self,
        score: ArrayLike,
        y: ArrayLike,
        *,
        maturity_share: float | None = None,
        event_time: ArrayLike | None = None,
        label_time: ArrayLike | None = None,
        cutoff: Any = None,
    ) -> MaturityCalibrator:
        """Fit the calibrator on ``score`` and 0/1 labels ``y``; returns self."""
        yb, s = _validate_scores_labels(y, score)
        if maturity_share is not None:
            m = float(maturity_share)
            if not math.isfinite(m) or not self.min_maturity <= m <= 1.0:
                raise ValueError(f"maturity_share must be in [{self.min_maturity}, 1.0]")
            self.maturity_share = m
        elif event_time is not None and label_time is not None and cutoff is not None:
            self.maturity_share = estimate_maturity_share(
                event_time, label_time, yb.astype(int), cutoff, min_maturity=self.min_maturity
            )
        else:
            self.maturity_share = 1.0

        # When event_time and cutoff are provided, fit strictly on pre-cutoff events (and labels arrived by cutoff).
        if event_time is not None and cutoff is not None:
            t_arr = to_seconds(pd.Series(event_time))
            if t_arr.size != s.size:
                raise ValueError("event_time must have the same length as score")
            cut = float(to_seconds(pd.Series([cutoff]))[0]) if not isinstance(cutoff, (int, float, np.number)) else float(cutoff)
            if not math.isfinite(cut):
                raise ValueError("cutoff must be finite")
            pre = t_arr < cut
            if not pre.any():
                raise ValueError("no calibration rows strictly before cutoff")
            s = s[pre]
            yb = yb[pre]
            if label_time is not None:
                lt_arr = to_seconds(pd.Series(label_time))
                if lt_arr.size != t_arr.size:
                    raise ValueError("label_time must have the same length as score")
                lt_pre = lt_arr[pre]
                yb = yb & (~np.isfinite(lt_pre) | (lt_pre <= cut))

        self._constant = None
        self._x_thresholds = None
        self._y_thresholds = None

        if not yb.any() or yb.all() or float(np.ptp(s)) == 0.0:
            self._constant = float(np.mean(yb))
            self._fitted = True
            return self

        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(s, yb.astype("float64"))
            self._x_thresholds = np.asarray(iso.X_thresholds_, dtype="float64")
            self._y_thresholds = np.asarray(iso.y_thresholds_, dtype="float64")
        else:
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(s.reshape(-1, 1), yb.astype(int))
            self._coef = float(np.asarray(lr.coef_, dtype="float64").ravel()[0])
            self._intercept = float(np.asarray(lr.intercept_, dtype="float64").ravel()[0])
        self._fitted = True
        return self

    def predict_observed(self, score: ArrayLike) -> np.ndarray:
        """Predict observed-label fraud probability in ``[0, 1]`` before maturity adjustment."""
        if not self._fitted:
            raise RuntimeError("call fit before predict")
        s = np.asarray(score, dtype="float64")
        if s.ndim != 1 or not np.isfinite(s).all():
            raise ValueError("score must be a finite 1D array")
        if self._constant is not None:
            return np.full(s.size, self._constant, dtype="float64")
        if self.method == "isotonic":
            assert self._x_thresholds is not None and self._y_thresholds is not None
            return np.interp(s, self._x_thresholds, self._y_thresholds).astype("float64")
        logits = np.clip(self._coef * s + self._intercept, -500.0, 500.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype("float64")

    def predict_proba(self, score: ArrayLike) -> np.ndarray:
        """Predict maturity-adjusted eventual fraud probability in ``[0, 1]``."""
        p_obs = self.predict_observed(score)
        return np.clip(p_obs / self.maturity_share, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialise fitted state to a plain JSON-safe dictionary (never pickle)."""
        if not self._fitted:
            raise RuntimeError("call fit before serialising")
        return {
            "format": 1,
            "method": self.method,
            "min_maturity": self.min_maturity,
            "maturity_share": self.maturity_share,
            "constant": self._constant,
            "x_thresholds": None if self._x_thresholds is None else self._x_thresholds.tolist(),
            "y_thresholds": None if self._y_thresholds is None else self._y_thresholds.tolist(),
            "coef": self._coef,
            "intercept": self._intercept,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaturityCalibrator:
        """Restore a calibrator from :meth:`to_dict`."""
        if data.get("format") != 1:
            raise ValueError(f"unsupported MaturityCalibrator format: {data.get('format')!r}")
        cal = cls(method=data["method"], min_maturity=float(data.get("min_maturity", _MIN_MATURITY)))
        m = float(data["maturity_share"])
        if not math.isfinite(m) or not 0.0 < m <= 1.0:
            raise ValueError("maturity_share must be a finite number in (0, 1]")
        cal.maturity_share = m
        if data.get("constant") is not None:
            c = float(data["constant"])
            if not math.isfinite(c) or not 0.0 <= c <= 1.0:
                raise ValueError("constant must be a finite probability in [0, 1]")
            cal._constant = c
        else:
            cal._constant = None
        if data.get("x_thresholds") is not None or data.get("y_thresholds") is not None:
            if data.get("x_thresholds") is None or data.get("y_thresholds") is None:
                raise ValueError("x_thresholds and y_thresholds must both be present")
            xt = np.asarray(data["x_thresholds"], dtype="float64")
            yt = np.asarray(data["y_thresholds"], dtype="float64")
            if xt.ndim != 1 or yt.ndim != 1 or xt.size == 0 or xt.size != yt.size:
                raise ValueError("x_thresholds and y_thresholds must be non-empty 1D arrays of equal length")
            if not np.isfinite(xt).all() or not np.isfinite(yt).all():
                raise ValueError("x_thresholds and y_thresholds must be finite")
            if xt.size > 1 and not bool(np.all(np.diff(xt) >= 0.0)):
                raise ValueError("x_thresholds must be sorted in non-decreasing order")
            if bool(np.any((yt < 0.0) | (yt > 1.0))):
                raise ValueError("y_thresholds must lie in [0, 1]")
            cal._x_thresholds = xt
            cal._y_thresholds = yt
        elif cal.method == "isotonic" and cal._constant is None:
            raise ValueError("isotonic calibrator requires x_thresholds/y_thresholds or constant")
        coef = float(data.get("coef", 0.0))
        intercept = float(data.get("intercept", 0.0))
        if not (math.isfinite(coef) and math.isfinite(intercept)):
            raise ValueError("coef and intercept must be finite")
        cal._coef = coef
        cal._intercept = intercept
        cal._fitted = True
        return cal

    def save(self, path: str | Path) -> Path:
        """Write the calibrator as plain JSON to ``path`` and return the path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> MaturityCalibrator:
        """Load a calibrator written by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ConformalSummary:
    """Conformal quantile cutoffs and sample sizes for one group (``score > threshold`` satisfies ``p_legit <= alpha``)."""

    n_legit: int
    n_fraud: int
    decline_threshold: float
    review_threshold: float
    step_up_threshold: float
    alpha_decline: float
    alpha_review: float
    alpha_step_up: float


def _conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile: ``s_(ceil((1 - alpha) * (n + 1)))``, or ``+inf`` when ``n`` is too small."""
    n = int(sorted_scores.size)
    if n == 0:
        return math.inf
    rank = math.ceil((1.0 - alpha) * (n + 1))
    if rank > n:
        return math.inf
    if rank <= 1:
        return float(sorted_scores[0])
    return float(sorted_scores[rank - 1])


def _p_values_upper(sorted_cal: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Vectorised finite-sample conformal p-value ``(1 + #{cal >= s}) / (n + 1)``."""
    n = int(sorted_cal.size)
    if n == 0:
        return np.ones(scores.size, dtype="float64")
    idx = np.searchsorted(sorted_cal, scores, side="left")
    n_ge = n - idx
    return (1.0 + n_ge.astype("float64")) / float(n + 1)


class ConformalRiskController:
    """Split and Mondrian conformal risk controller for fraud scores.

    Given a calibration split of legitimate (and optional fraud) risk scores, computes exact finite-sample conformal
    p-values and four-zone triage decisions (``decline``, ``review``, ``step_up``, ``approve``) guaranteeing that for
    exchangeable legitimate events the false-positive rate of each tier does not exceed its ``alpha_*`` budget.

    Passing ``groups`` (e.g. payment rail or amount tier) enables **Mondrian** (group-conditional) calibration: any
    group with at least ``min_group_size`` legitimate calibration rows gets its own distribution-free quantile, while
    unseen or sparse groups fall back cleanly to the global calibration distribution.
    """

    def __init__(
        self,
        *,
        alpha_decline: float = 0.001,
        alpha_review: float = 0.01,
        alpha_step_up: float = 0.05,
        min_group_size: int = 50,
    ) -> None:
        if not (0.0 < alpha_decline <= alpha_review <= alpha_step_up < 1.0):
            raise ValueError("alphas must satisfy 0 < alpha_decline <= alpha_review <= alpha_step_up < 1")
        if min_group_size < 1:
            raise ValueError("min_group_size must be at least 1")
        self.alpha_decline = float(alpha_decline)
        self.alpha_review = float(alpha_review)
        self.alpha_step_up = float(alpha_step_up)
        self.min_group_size = int(min_group_size)
        self._fitted: bool = False
        self._global_neg: np.ndarray = np.zeros(0, dtype="float64")
        self._global_pos: np.ndarray = np.zeros(0, dtype="float64")
        self._group_neg: dict[str, np.ndarray] = {}
        self._group_pos: dict[str, np.ndarray] = {}

    def fit(
        self,
        score: ArrayLike,
        y: ArrayLike,
        *,
        groups: ArrayLike | None = None,
    ) -> ConformalRiskController:
        """Calibrate on held-out ``score`` and 0/1 labels ``y`` (optionally conditioned on ``groups``)."""
        yb, s = _validate_scores_labels(y, score)
        neg = s[~yb]
        if neg.size == 0:
            raise ValueError("calibration set must contain at least one legitimate (y == 0) row")
        self._global_neg = np.sort(neg)
        self._global_pos = np.sort(-s[yb]) if yb.any() else np.zeros(0, dtype="float64")
        self._group_neg = {}
        self._group_pos = {}

        if groups is not None:
            g = np.asarray(groups, dtype=object)
            if g.shape != s.shape:
                raise ValueError("groups must have the same length as score")
            labels = np.array([str(x) for x in g], dtype=object)
            for name in sorted(set(labels.tolist())):
                mask = labels == name
                g_neg = s[mask & ~yb]
                if g_neg.size >= self.min_group_size:
                    self._group_neg[name] = np.sort(g_neg)
                    g_pos = s[mask & yb]
                    if g_pos.size >= self.min_group_size:
                        self._group_pos[name] = np.sort(-g_pos)
        self._fitted = True
        return self

    def _require_fit(self) -> None:
        if not self._fitted:
            raise RuntimeError("call fit before querying ConformalRiskController")

    @property
    def groups(self) -> tuple[str, ...]:
        """Mondrian groups that met ``min_group_size`` and carry dedicated calibration quantiles."""
        return tuple(sorted(self._group_neg))

    def summary(self, group: str | None = None) -> ConformalSummary:
        """Thresholds and calibration sample sizes for ``group`` (or global when ``group`` is None or sparse)."""
        self._require_fit()
        key = None if group is None else str(group)
        neg = self._group_neg.get(key, self._global_neg) if key is not None else self._global_neg
        pos = self._group_pos.get(key, self._global_pos) if key is not None else self._global_pos
        return ConformalSummary(
            n_legit=int(neg.size),
            n_fraud=int(pos.size),
            decline_threshold=_conformal_quantile(neg, self.alpha_decline),
            review_threshold=_conformal_quantile(neg, self.alpha_review),
            step_up_threshold=_conformal_quantile(neg, self.alpha_step_up),
            alpha_decline=self.alpha_decline,
            alpha_review=self.alpha_review,
            alpha_step_up=self.alpha_step_up,
        )

    def p_legit(self, score: ArrayLike, *, groups: ArrayLike | None = None) -> np.ndarray:
        """Conformal p-value under the legitimate null: small values indicate strong evidence of fraud."""
        self._require_fit()
        s = np.asarray(score, dtype="float64")
        if s.ndim != 1 or not np.isfinite(s).all():
            raise ValueError("score must be a finite 1D array")
        if groups is None or not self._group_neg:
            return _p_values_upper(self._global_neg, s)
        g = np.asarray(groups, dtype=object)
        if g.shape != s.shape:
            raise ValueError("groups must have the same length as score")
        out = _p_values_upper(self._global_neg, s)
        labels = np.array([str(x) for x in g], dtype=object)
        for name, cal in self._group_neg.items():
            mask = labels == name
            if mask.any():
                out[mask] = _p_values_upper(cal, s[mask])
        return out

    def p_fraud(self, score: ArrayLike, *, groups: ArrayLike | None = None) -> np.ndarray:
        """Conformal p-value under the fraud null (using ``-score``): small values indicate legitimate behaviour."""
        self._require_fit()
        s = np.asarray(score, dtype="float64")
        if s.ndim != 1 or not np.isfinite(s).all():
            raise ValueError("score must be a finite 1D array")
        neg_s = -s
        if groups is None or not self._group_pos:
            return _p_values_upper(self._global_pos, neg_s)
        g = np.asarray(groups, dtype=object)
        if g.shape != s.shape:
            raise ValueError("groups must have the same length as score")
        out = _p_values_upper(self._global_pos, neg_s)
        labels = np.array([str(x) for x in g], dtype=object)
        for name, cal in self._group_pos.items():
            mask = labels == name
            if mask.any():
                out[mask] = _p_values_upper(cal, neg_s[mask])
        return out

    def prediction_sets(
        self,
        score: ArrayLike,
        *,
        alpha_legit: float | None = None,
        alpha_fraud: float = 0.05,
        groups: ArrayLike | None = None,
    ) -> pd.DataFrame:
        """Class-conditional conformal prediction sets with columns ``p_legit``, ``p_fraud``, ``include_legit``,
        ``include_fraud``, ``set_size`` and ``ambiguous``.
        """
        al = self.alpha_review if alpha_legit is None else float(alpha_legit)
        af = float(alpha_fraud)
        if not (0.0 < al < 1.0 and 0.0 < af < 1.0):
            raise ValueError("alpha_legit and alpha_fraud must be in (0, 1)")
        pl = self.p_legit(score, groups=groups)
        pf = self.p_fraud(score, groups=groups)
        inc_legit = pl > al
        inc_fraud = pf > af
        size = inc_legit.astype("int64") + inc_fraud.astype("int64")
        return pd.DataFrame(
            {
                "p_legit": pl,
                "p_fraud": pf,
                "include_legit": inc_legit,
                "include_fraud": inc_fraud,
                "set_size": size,
                "ambiguous": size == 2,
            }
        )

    def triage(self, score: ArrayLike, *, groups: ArrayLike | None = None) -> np.ndarray:
        """Assign each event to ``decline``, ``review``, ``step_up`` or ``approve`` under finite-sample FPR caps."""
        pl = self.p_legit(score, groups=groups)
        return np.where(
            pl <= self.alpha_decline,
            "decline",
            np.where(pl <= self.alpha_review, "review", np.where(pl <= self.alpha_step_up, "step_up", "approve")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise calibrated quantiles/scores to plain JSON (never pickle)."""
        self._require_fit()
        return {
            "format": 1,
            "alpha_decline": self.alpha_decline,
            "alpha_review": self.alpha_review,
            "alpha_step_up": self.alpha_step_up,
            "min_group_size": self.min_group_size,
            "global_neg": self._global_neg.tolist(),
            "global_pos": self._global_pos.tolist(),
            "group_neg": {k: v.tolist() for k, v in sorted(self._group_neg.items())},
            "group_pos": {k: v.tolist() for k, v in sorted(self._group_pos.items())},
        }

    @staticmethod
    def _validate_sorted_cal(raw: Any, name: str, *, allow_empty: bool) -> np.ndarray:
        arr = np.asarray(raw, dtype="float64")
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1D array")
        if not allow_empty and arr.size == 0:
            raise ValueError(f"{name} must be non-empty")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} must contain only finite values")
        if arr.size > 1 and not bool(np.all(np.diff(arr) >= 0.0)):
            raise ValueError(f"{name} must be sorted in non-decreasing order")
        return arr

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConformalRiskController:
        """Restore a controller from :meth:`to_dict`."""
        if data.get("format") != 1:
            raise ValueError(f"unsupported ConformalRiskController format: {data.get('format')!r}")
        ctrl = cls(
            alpha_decline=float(data["alpha_decline"]),
            alpha_review=float(data["alpha_review"]),
            alpha_step_up=float(data["alpha_step_up"]),
            min_group_size=int(data.get("min_group_size", 50)),
        )
        ctrl._global_neg = cls._validate_sorted_cal(data["global_neg"], "global_neg", allow_empty=False)
        ctrl._global_pos = cls._validate_sorted_cal(data.get("global_pos", []), "global_pos", allow_empty=True)
        raw_gneg = data.get("group_neg", {})
        raw_gpos = data.get("group_pos", {})
        if not isinstance(raw_gneg, dict) or not isinstance(raw_gpos, dict):
            raise ValueError("group_neg and group_pos must be mappings")
        ctrl._group_neg = {
            str(k): cls._validate_sorted_cal(v, f"group_neg[{k!r}]", allow_empty=False) for k, v in raw_gneg.items()
        }
        ctrl._group_pos = {
            str(k): cls._validate_sorted_cal(v, f"group_pos[{k!r}]", allow_empty=True) for k, v in raw_gpos.items()
        }
        ctrl._fitted = True
        return ctrl
