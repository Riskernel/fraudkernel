"""Recipe R3: from a public news case to a simulator scenario.

A model reads a public write-up of a fraud case and proposes a scenario config. Code decides: the
scenario must exist, every parameter must be a known option inside a documented range, and the
rendered world must pass realism guards (no single signal that separates fraud from legitimate
events with an AUC of 0.95 or more, and skilled operators must blend in at least as often as sloppy
ones). Only then does the frame count as a case.

Every option changes the rendered events except ``label_maturity_days``: it leaves the events alone and sets the
training-label view (``CaseResult.train_labels``) a team would have at the end of the world's horizon.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraudkernel.sim import SimConfig, list_scenarios, make
from fraudkernel.sim.labels import labels_as_of

from .llm import LLMClient, extract_json

# name -> (low, high, is_int). Documented ranges; tune only with a source or an "illustrative" label.
RANGES: dict[str, tuple[float, float, bool]] = {
    "fraud_rate": (0.0005, 0.10, False),
    "friendly_fraud_rate": (0.0, 0.10, False),
    "horizon_days": (30, 730, True),
    "label_maturity_days": (7, 180, False),
    "review_rate": (0.001, 0.10, False),
    "audit_rate": (0.0, 0.05, False),
    "review_delay_median_hours": (0.5, 168.0, False),
    "legit_travel_rate": (0.0, 0.5, False),
    "legit_quick_session_rate": (0.0, 0.6, False),
    "legit_shared_device_rate": (0.0, 0.5, False),
    "legit_nat_ip_rate": (0.0, 0.6, False),
    "fraud_skilled_rate": (0.0, 1.0, False),
    "fraud_blend_skilled": (0.0, 1.0, False),
    "fraud_blend_sloppy": (0.0, 1.0, False),
    "mule_pool_factor": (1.0, 50.0, False),
    "mule_life_days": (1.0, 90.0, False),
    "legit_new_payee_rate": (0.0, 0.6, False),
    "legit_external_rate": (0.0, 0.3, False),
    "legit_new_device_rate": (0.0, 0.3, False),
}
AUC_CEILING = 0.95
MIN_FRAUD_FOR_GUARD = 20
_NOT_SIGNALS = {
    "event_id", "event_time", "case_id", "is_fraud", "observed_label", "label_time", "review_time", "label_source",
    "loss_usd", "friendly_fraud", "reviewed", "typology", "legacy_score", "hop",
}  # fmt: skip


@dataclass
class ScenarioProposal:
    """A validated proposal: scenario name, option overrides, and the model's one-line reason."""

    scenario: str
    options: dict[str, float] = field(default_factory=dict)
    rationale: str = ""


def validate_scenario(raw: Any, scenarios: Mapping[str, str] | None = None) -> tuple[ScenarioProposal | None, list[str]]:
    """Check a raw proposal. Returns ``(proposal, [])`` or ``(None, problems)``; never raises on bad input."""
    scenarios = scenarios if scenarios is not None else list_scenarios()
    problems: list[str] = []
    if not isinstance(raw, dict):
        return None, ["proposal must be a JSON object"]
    extra = set(raw) - {"scenario", "options", "rationale"}
    if extra:
        problems.append(f"unknown keys {sorted(extra)}")
    name = raw.get("scenario")
    if name not in scenarios:
        problems.append(f"scenario {name!r} is not one of {sorted(scenarios)}")
    opts_in = raw.get("options", {})
    if not isinstance(opts_in, dict):
        return None, problems + ["options must be an object"]
    options: dict[str, float] = {}
    for k, v in opts_in.items():
        if k not in RANGES:
            problems.append(f"option {k!r} is not tunable here; allowed: {sorted(RANGES)}")
            continue
        lo, hi, is_int = RANGES[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            problems.append(f"{k} must be a finite number")
        elif not lo <= v <= hi:
            problems.append(f"{k}={v} is outside the allowed range [{lo:g}, {hi:g}]")
        else:
            options[k] = int(round(v)) if is_int else float(v)
    skilled, sloppy = options.get("fraud_blend_skilled"), options.get("fraud_blend_sloppy")
    if skilled is not None and sloppy is not None and skilled < sloppy:
        problems.append("fraud_blend_skilled must be at least fraud_blend_sloppy")
    if problems:
        return None, problems
    return ScenarioProposal(str(name), options, str(raw.get("rationale", ""))[:300]), []


def signal_aucs(df: pd.DataFrame) -> pd.Series:
    """Best single-column AUC (folded above 0.5) of every numeric non-ground-truth column against ``is_fraud``."""
    y = df["is_fraud"].to_numpy().astype(int)
    out = {}
    for c in df.columns:
        if c in _NOT_SIGNALS or c.endswith("_id") or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        v = df[c].to_numpy("float64")
        v = np.where(np.isnan(v), np.nanmedian(v) if (~np.isnan(v)).any() else 0.0, v)
        if np.ptp(v) == 0:
            continue
        a = roc_auc_score(y, v)
        out[c] = max(a, 1 - a)
    return pd.Series(out, dtype="float64").sort_values(ascending=False)


@dataclass
class CaseResult:
    """A rendered case: the proposal, the frame, and the realism guard table."""

    proposal: ScenarioProposal
    frame: pd.DataFrame
    guards: pd.DataFrame
    accepted: bool
    problems: list[str]
    train_labels: pd.Series  # what a team could train on at the end of the horizon (NaN = unknown); see label_view_summary
    label_view: dict[str, int]


def label_view_summary(frame: pd.DataFrame, train_labels: pd.Series) -> dict[str, int]:
    """Count the fraud events in a training-label view: labelled fraud, treated as legitimate, or still unknown."""
    fraud = frame["is_fraud"].to_numpy().astype(bool)
    t = train_labels.to_numpy("float64")[fraud]
    return {
        "events": len(frame),
        "fraud_events": int(fraud.sum()),
        "fraud_labelled_fraud": int((t == 1.0).sum()),
        "fraud_treated_legitimate": int((t == 0.0).sum()),
        "fraud_unknown": int(np.isnan(t).sum()),
    }


def render_case(proposal: ScenarioProposal, *, n_events: int = 20_000, seed: int = 0) -> CaseResult:
    """Simulate ``proposal`` and apply the realism guards. ``accepted`` is True only if all pass."""
    df = make(proposal.scenario, seed=seed, n_events=n_events, **proposal.options)
    n_fraud = int(df["is_fraud"].sum())
    aucs = signal_aucs(df) if n_fraud >= MIN_FRAUD_FOR_GUARD else pd.Series(dtype="float64")
    rows = [{"guard": "enough fraud events to check", "value": float(n_fraud), "limit": float(MIN_FRAUD_FOR_GUARD),
             "passed": n_fraud >= MIN_FRAUD_FOR_GUARD}]  # fmt: skip
    top = aucs.head(1)
    if len(top):
        rows.append({"guard": f"best single-signal AUC ({top.index[0]})", "value": float(top.iloc[0]), "limit": AUC_CEILING,
                     "passed": bool(top.iloc[0] < AUC_CEILING)})  # fmt: skip
    cfg = SimConfig(scenario=proposal.scenario).with_overrides(**proposal.options)
    rows.append({"guard": "skilled operators blend at least as often as sloppy", "value": cfg.fraud_blend_skilled,
                 "limit": cfg.fraud_blend_sloppy, "passed": cfg.fraud_blend_skilled >= cfg.fraud_blend_sloppy})  # fmt: skip
    guards = pd.DataFrame(rows)
    problems = [
        f"guard failed: {r.guard} (value {r.value:.3f}, limit {r.limit:.3f})" for r in guards.itertuples() if not r.passed
    ]
    # The labels a team could train on when the world ends. ``label_maturity_days`` (read from ``df.attrs``) decides which
    # events with no label yet count as legitimate; it never changes the events or when labels arrive.
    end = pd.Timestamp(df.attrs["start"]) + pd.Timedelta(days=df.attrs["horizon_days"])
    train_labels = labels_as_of(df, end)
    return CaseResult(proposal, df, guards, not problems, problems, train_labels, label_view_summary(df, train_labels))


PROMPT_SCENARIOS = ("cnp_card_testing", "app_scam_mules", "ato_payout_change", "promo_abuse")

SCENARIO_SYSTEM = "You turn public fraud case write-ups into simulator settings. Answer with one JSON object and nothing else."


def scenario_prompt(case_text: str, scenarios: Mapping[str, str] | None = None) -> str:
    """The prompt the LLM sends: the write-up, the scenarios on offer and the allowed ranges.

    By default the prompt offers only the scenarios the recorded R3 cassette was made with
    (``PROMPT_SCENARIOS``), so adding scenarios to the registry does not change the cassette key.
    """
    if scenarios is None:
        everything = list_scenarios()
        scenarios = {k: everything[k] for k in PROMPT_SCENARIOS if k in everything}
    ranges = {k: [lo, hi] for k, (lo, hi, _) in RANGES.items()}
    return (
        "Read the public case write-up below and choose the closest simulator scenario, then set only the options "
        "the write-up supports. Leave an option out when the text does not speak to it. When the text gives only a "
        "qualitative hint (for example reports that 'trickle in over weeks' point to a longer label_maturity_days), "
        "a rough value inside the range is fine; say in the rationale that it is a judgement, not a figure from the text.\n"
        f"Scenarios: {json.dumps(dict(scenarios))}\n"
        f"Allowed options and ranges: {json.dumps(ranges)}\n"
        'Answer {"scenario": name, "options": {option: number}, "rationale": one sentence}.\n'
        "Case write-up:\n" + case_text.strip()
    )


def propose_scenario(client: LLMClient, case_text: str, *, temperature: float = 0.0) -> Any:
    """Ask ``client`` for a raw scenario proposal for ``case_text`` (validate it with :func:`validate_scenario`)."""
    r = client.complete(scenario_prompt(case_text), system=SCENARIO_SYSTEM, temperature=temperature, max_tokens=1200)
    return extract_json(r.text)
