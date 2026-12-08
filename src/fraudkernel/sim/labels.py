"""Label process: late reports, friendly fraud, and labels only on reviewed alerts.

The simulator knows the truth (``is_fraud``). What a fraud team *observes* is different:

* fraud is reported (chargeback, victim report, audit) with a delay, or never;
* some legitimate events are disputed anyway (friendly fraud);
* a legacy alert queue reviews a small share of events, and a review reveals the truth fast;
* everything else has no label at all (``observed_label`` is missing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import DAY, TYP, TYPOLOGIES
from .config import FRIENDLY_FRAUD_SPEC, LabelSpec, SimConfig


def _spec_arrays(specs: dict[str, LabelSpec]):
    k = len(TYPOLOGIES)
    cols = {n: np.zeros(k) for n in ("p", "med", "sig", "lo", "hi", "case", "trace", "end")}
    for name, s in specs.items():
        i = TYP[name]
        cols["p"][i], cols["med"][i], cols["sig"][i] = s.report_prob, s.median_days, s.sigma
        cols["lo"][i], cols["hi"][i] = s.min_days, s.max_days
        cols["case"][i], cols["trace"][i] = float(s.by_case), s.trace_lag_hours * 3600.0
        cols["end"][i] = float(s.anchor_end)
    cols["med"][cols["med"] == 0] = 1.0
    return cols


def apply_label_process(
    rng: np.random.Generator,
    t: np.ndarray,
    typ: np.ndarray,
    case: np.ndarray,
    hop: np.ndarray,
    legacy_score: np.ndarray,
    ff_eligible: np.ndarray,
    cfg: SimConfig,
    ff_rate: float,
) -> dict[str, np.ndarray]:
    """Return label columns. All times are seconds from simulation start (NaN = not applicable)."""
    n = t.size
    is_fraud = typ != TYP["legit"]
    sp = _spec_arrays(cfg.label_specs)

    # ---- fraud reports ----------------------------------------------------------------
    p, med, sig, lo, hi = (sp[k][typ] for k in ("p", "med", "sig", "lo", "hi"))
    by_case = (sp["case"][typ] > 0) & (case >= 0) & is_fraud
    rep_time = np.full(n, np.nan)

    row = is_fraud & ~by_case
    reported = row & (rng.random(n) < p)
    d = np.clip(rng.lognormal(np.log(med * DAY), sig), lo * DAY, hi * DAY)
    rep_time[reported] = t[reported] + d[reported]

    if by_case.any():
        idx = np.flatnonzero(by_case)
        uniq, first, inv = np.unique(case[idx], return_index=True, return_inverse=True)
        fi = idx[first]  # one representative row per case (spec identical within a case)
        start = np.full(uniq.size, np.inf)
        np.minimum.at(start, inv, t[idx])
        last = np.full(uniq.size, -np.inf)
        np.maximum.at(last, inv, t[idx])
        start = np.where(sp["end"][typ[fi]] > 0, last, start)  # anchor_end: the report follows the last event
        c_rep = rng.random(uniq.size) < p[fi]
        c_delay = np.clip(rng.lognormal(np.log(med[fi] * DAY), sig[fi]), lo[fi] * DAY, hi[fi] * DAY)
        trace = sp["trace"][typ[idx]] * hop[idx] * rng.exponential(1.0, idx.size)
        arr = np.maximum(start[inv] + c_delay[inv] + trace, t[idx] + 60.0)
        rep_time[idx[c_rep[inv]]] = arr[c_rep[inv]]

    # ---- friendly fraud ---------------------------------------------------------------
    ff = ~is_fraud & ff_eligible & (rng.random(n) < ff_rate)
    s = FRIENDLY_FRAUD_SPEC
    ffd = np.clip(rng.lognormal(np.log(s.median_days * DAY), s.sigma, n), s.min_days * DAY, s.max_days * DAY)
    rep_time[ff] = t[ff] + ffd[ff]

    # ---- legacy review queue (selection bias) ------------------------------------------
    k = int(n * cfg.review_rate)
    reviewed = np.zeros(n, bool)
    if k > 0:
        thr = np.partition(legacy_score, n - k)[n - k]
        reviewed = legacy_score >= thr
    reviewed |= rng.random(n) < cfg.audit_rate
    rv_delay = np.maximum(300.0, rng.lognormal(np.log(cfg.review_delay_median_hours * 3600), 0.8, n))
    review_time = np.where(reviewed, t + rv_delay, np.nan)

    # ---- observed label: whichever evidence arrives first -----------------------------------
    use_review = reviewed & (np.isnan(rep_time) | (review_time <= rep_time))
    use_report = ~use_review & ~np.isnan(rep_time)
    observed = np.full(n, np.nan)
    observed[use_review] = is_fraud[use_review]
    observed[use_report] = 1.0
    label_time = np.where(use_review, review_time, np.where(use_report, rep_time, np.nan))
    source = np.zeros(n, np.int8)  # 0 none, 1 review, 2 report
    source[use_review], source[use_report] = 1, 2
    return {
        "friendly_fraud": ff, "reviewed": reviewed, "review_time": review_time,
        "observed_label": observed, "label_source": source, "label_time": label_time,
    }  # fmt: skip


def labels_as_of(df: pd.DataFrame, t: float | pd.Timestamp, maturity_days: float | None = None) -> pd.Series:
    """What a team could train on at time ``t``: the labels known then, with honest immaturity.

    * label already arrived (``label_time <= t``): the observed label (0 or 1);
    * event older than ``maturity_days`` with no label yet: treated as legitimate (0). This is how
      teams label in practice, and it quietly turns late fraud into negatives;
    * younger events with no label yet: ``NaN`` (unknown, excluded from training).
    """
    ts = pd.Timestamp(t)
    if maturity_days is None:
        maturity_days = float(df.attrs.get("label_maturity_days", 90.0))
    arrived = df["label_time"].notna() & (df["label_time"] <= ts)
    mature = df["event_time"] <= ts - pd.Timedelta(days=maturity_days)
    out = pd.Series(np.nan, index=df.index, name="label_as_of")
    out[mature & ~arrived] = 0.0
    out[arrived] = df.loc[arrived, "observed_label"].astype(float)
    out[df["event_time"] > ts] = np.nan
    return out
