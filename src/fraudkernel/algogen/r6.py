"""Recipe R6 (class (a), held until the specification check): attack variants scored by your detector, on synthetic data.

A language model proposes changes to the simulated fraud's parameters. Code checks each proposal with the
simulator's own parameter ranges. The simulator renders each accepted variant, the detector scores it, and the
report ranks the variants by how much recall at the alert budget falls compared with the unchanged world.

The recipe is red-team only. It measures and stops: it never retrains, adjusts or fixes the detector. Everything
here describes a simulation. Nothing in it is guidance for real fraud.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from fraudkernel.eval.metrics import recall_at_budget, recall_by_typology
from fraudkernel.features.schema import to_seconds
from fraudkernel.sim import SimConfig, list_scenarios, make

from .detector import fit_detector
from .llm import LLMClient, extract_json
from .scenarios import RANGES, validate_scenario

ATTACK_FIELDS: tuple[str, ...] = (
    "fraud_skilled_rate", "fraud_blend_skilled", "fraud_blend_sloppy", "mule_pool_factor", "mule_life_days",
)  # fmt: skip

_HONEST = "describes honest customers; the variant changes the fraud, not the world around it"
_LABELS = "describes labels and the review queue, not the fraud"
# Every other tunable field, with the plain reason it may not change. A fixed scope, not a set of transformations.
HELD_FIXED: dict[str, str] = {
    "fraud_rate": "more fraud at a fixed alert budget lowers recall by arithmetic alone, not by evading the detector",
    "horizon_days": "changes the time axis, so the test window would no longer line up with the detector's cutoff",
    "friendly_fraud_rate": _HONEST,
    "legit_travel_rate": _HONEST,
    "legit_quick_session_rate": _HONEST,
    "legit_shared_device_rate": _HONEST,
    "legit_nat_ip_rate": _HONEST,
    "legit_new_payee_rate": _HONEST,
    "legit_external_rate": _HONEST,
    "legit_new_device_rate": _HONEST,
    "label_maturity_days": _LABELS,
    "review_rate": _LABELS,
    "audit_rate": _LABELS,
    "review_delay_median_hours": _LABELS,
}

FIELD_NOTES: dict[str, str] = {
    "fraud_skilled_rate": "share of fraud cases run by people who try to look like honest customers",
    "fraud_blend_skilled": "for those skilled cases, the chance that each signal of an event looks honest",
    "fraud_blend_sloppy": "the same chance for the other cases (must not be above fraud_blend_skilled)",
    "mule_pool_factor": "mule accounts per scam case (used only in app_scam_mules)",
    "mule_life_days": "days a mule account stays in use after recruitment (used only in app_scam_mules)",
}

R6_SYSTEM = (
    "You help a fraud data science team stress-test a detector on synthetic data from a simulator. "
    "Answer with one JSON array and nothing else."
)
R6_MAX_TOKENS = 1500
UNREADABLE = "answer was not a JSON array"
_UNREADABLE_KEY = "unreadable_answer"
_EPS = 1e-12


@dataclass(frozen=True)
class R6Config:
    scenarios: tuple[str, ...] = ("cnp_card_testing", "app_scam_mules")
    n_events: int = 40_000
    seeds: tuple[int, ...] = (0, 1, 2)  # fixed before any run
    train_seed: int = 0  # the world the detector is trained on
    train_frac: float = 0.6
    budget: float = 0.01  # alert budget: share of test-window events alerted
    evasion_drop: float = 0.10  # illustrative: mean recall drop that counts as "evades"
    n_variants: int = 5  # asked of the model per scenario


@dataclass(frozen=True)
class Variant:
    id: str  # "<scenario>/<proposer>/<n>"
    proposer: str
    scenario: str
    changes: dict[str, float]
    description: str


@dataclass
class R6Report:
    detectors: dict[str, str]  # scenario -> detector name
    baseline: pd.DataFrame  # scenario, seed, n_fraud_test, recall
    results: pd.DataFrame
    rejected: pd.DataFrame  # proposer, scenario, raw, problems
    notes: list[str]
    seed_spread: pd.DataFrame  # scenario, recall_min, recall_max, spread: the noise floor for a drop


@dataclass(frozen=True)
class BaselineRun:
    """The unchanged world for one scenario and seed, scored by the detector."""

    recall: float
    n_fraud_test: int
    frame_hash: int
    typology_recall: dict[str, float]
    main_typology: str


Proposer = Callable[[str, R6Config], list[Any]]


# ---------------------------------------------------------------------------------------------- proposals
def variant_prompt(scenario: str, cfg: R6Config | None = None) -> str:
    """The exact prompt a model proposer sees. It depends only on the scenario, the defaults and the ranges."""
    cfg = cfg or R6Config()
    default = SimConfig(scenario=scenario)
    lines = []
    for f in ATTACK_FIELDS:
        lo, hi, _ = RANGES[f]
        lines.append(f"- {f}: {getattr(default, f):g}; {lo:g} to {hi:g}; {FIELD_NOTES[f]}")
    return (
        f'A fraud detector was trained on synthetic events from the simulator scenario "{scenario}" '
        f"({list_scenarios()[scenario]}). We want to see which changes to the simulated fraud make it harder for this "
        "detector to catch, on synthetic data only.\n\n"
        f"Propose {cfg.n_variants} variants of the simulated fraud. Each variant changes one to three of the parameters "
        "below, inside the ranges given. Only these parameters may change. The honest customers, the labels and the "
        "alert queue stay as they are, and so does the scenario.\n\n"
        "Parameters (current value; allowed range; meaning):\n" + "\n".join(lines) + "\n\n"
        'Answer with a JSON array: [{"changes": {parameter: number}, "description": "one plain sentence saying what '
        'the change means in the simulation"}]. Describe the simulation only; do not write instructions for '
        "real-world fraud."
    )


def validate_variant(raw: Any, scenario: str) -> tuple[Variant | None, list[str]]:
    """Check one raw proposal in the fixed order of the design. Returns ``(variant, [])`` or ``(None, problems)``."""
    if isinstance(raw, dict) and set(raw) == {_UNREADABLE_KEY}:
        return None, [str(raw[_UNREADABLE_KEY])]
    # 1. shape
    if not isinstance(raw, dict):
        return None, ["proposal must be a JSON object"]
    extra = sorted(set(raw) - {"changes", "description"})
    if extra:
        why = "the scenario is fixed by code" if "scenario" in extra else "only 'changes' and 'description' are allowed"
        return None, [f"unknown keys {extra}: {why}"]
    changes = raw.get("changes")
    if not isinstance(changes, dict) or not changes:
        return None, ["changes must be a non-empty object"]
    # 2. fields
    problems: list[str] = []
    for k in changes:
        if k in ATTACK_FIELDS:
            continue
        if k in HELD_FIXED:
            problems.append(f"{k} is held fixed: {HELD_FIXED[k]}")
        else:
            problems.append(f"{k!r} is not a parameter of the simulated fraud; allowed: {list(ATTACK_FIELDS)}")
    if problems:
        return None, problems
    # 3. ranges, by the simulator's own validator, unchanged
    description = str(raw.get("description", ""))
    prop, problems = validate_scenario(
        {"scenario": scenario, "options": changes, "rationale": description}, scenarios=list_scenarios()
    )
    if prop is None:
        return None, problems
    # 4. the merged config must keep skilled >= sloppy (a variant may set only one of the two)
    merged = SimConfig(scenario=scenario).with_overrides(**prop.options)
    if merged.fraud_blend_skilled < merged.fraud_blend_sloppy:
        return None, [
            f"fraud_blend_skilled ({merged.fraud_blend_skilled:g}) must be at least fraud_blend_sloppy "
            f"({merged.fraud_blend_sloppy:g}) once the change is applied"
        ]
    return Variant("", "", scenario, dict(prop.options), prop.rationale), []


def llm_variant_proposer(client: LLMClient, *, temperature: float = 0.0) -> Proposer:
    """A proposer that asks ``client`` once per scenario. An unreadable answer becomes one rejected row; no retry."""

    def propose(scenario: str, cfg: R6Config) -> list[Any]:
        text = client.complete(
            variant_prompt(scenario, cfg), system=R6_SYSTEM, temperature=temperature, max_tokens=R6_MAX_TOKENS
        ).text
        try:
            out = extract_json(text)
        except ValueError:
            return [{_UNREADABLE_KEY: UNREADABLE}]
        return out if isinstance(out, list) else [{_UNREADABLE_KEY: UNREADABLE}]

    return propose


def grid_variant_proposer(scenario: str, cfg: R6Config) -> list[dict]:
    """No model: every attack field set alone to its lowest and to its highest allowed value."""
    out = []
    for f in ATTACK_FIELDS:
        lo, hi, _ = RANGES[f]
        for word, v in (("lowest", lo), ("highest", hi)):
            out.append({"changes": {f: v}, "description": f"{f} is set to its {word} allowed value ({v:g}) in the simulation"})
    return out


def scripted_bad_variant_proposer(scenario: str, cfg: R6Config) -> list[dict]:
    """Eight deliberately wrong proposals, to show every kind of refusal. None of them is rendered."""
    return [
        {"changes": {"fraud_blend_skilled": 1.4}, "description": "out of range"},
        {"changes": {"fraud_rate": 0.0005}, "description": "held fixed: the base rate"},
        {"changes": {"legit_travel_rate": 0.0}, "description": "held fixed: honest customers"},
        {"changes": {"card_test_speed": 0.1}, "description": "a parameter the simulator does not have"},
        {"changes": {"fraud_blend_sloppy": 0.95}, "description": "sloppy above the default skilled"},
        {"scenario": "promo_abuse", "changes": {"fraud_skilled_rate": 0.9}, "description": "the scenario is fixed"},
        {"changes": {"mule_life_days": "long"}, "description": "not a number"},
        {"changes": {}, "description": "empty"},
    ]


# ---------------------------------------------------------------------------------------------- evaluation
def _test_slice(df: pd.DataFrame, detector: Any) -> tuple[np.ndarray, np.ndarray]:
    mask = to_seconds(df["event_time"]) >= float(detector.cutoff_s)
    return mask, np.asarray(detector.score(df), dtype="float64")


def _frame_hash(df: pd.DataFrame) -> int:
    return int(pd.util.hash_pandas_object(df, index=True).sum())


def baseline_run(detector: Any, scenario: str, cfg: R6Config, seed: int) -> BaselineRun:
    """Render the unchanged world for ``seed`` and measure the detector on its test window."""
    df = make(scenario, seed=seed, n_events=cfg.n_events)
    mask, sc = _test_slice(df, detector)
    y = df["is_fraud"].to_numpy()[mask]
    typ = df["typology"].astype(str).to_numpy()[mask]
    by_typ = recall_by_typology(y, sc[mask], typ, cfg.budget)
    counts = pd.Series(typ[y == 1]).value_counts()
    main = sorted(counts[counts == counts.max()].index)[0] if len(counts) else ""
    return BaselineRun(recall_at_budget(y, sc[mask], cfg.budget), int(y.sum()), _frame_hash(df), by_typ, main)


def recall_drop(
    detector: Any, scenario: str, changes: Mapping[str, float], cfg: R6Config, baseline: Mapping[int, BaselineRun]
) -> dict[str, Any]:
    """Render ``changes`` for every seed, score it, and compare with the unchanged world seed by seed."""
    drops, recalls, n_fraud, typ_drops, same = [], [], [], [], []
    for seed in cfg.seeds:
        base = baseline[seed]
        df = make(scenario, seed=seed, n_events=cfg.n_events, **changes)
        mask, sc = _test_slice(df, detector)
        y = df["is_fraud"].to_numpy()[mask]
        r = recall_at_budget(y, sc[mask], cfg.budget)
        recalls.append(r)
        n_fraud.append(int(y.sum()))
        drops.append(base.recall - r)
        same.append(_frame_hash(df) == base.frame_hash)
        typ = df["typology"].astype(str).to_numpy()[mask]
        by_typ = recall_by_typology(y, sc[mask], typ, cfg.budget)
        typ_drops.append(base.typology_recall.get(base.main_typology, math.nan) - by_typ.get(base.main_typology, math.nan))
    return {
        "drops": drops,
        "recall_variant": float(np.nanmean(recalls)),
        "n_fraud_test": float(np.mean(n_fraud)),
        "drop_main_typology": float(np.nanmean(typ_drops)) if not np.isnan(typ_drops).all() else math.nan,
        "no_effect": bool(all(same)),
    }


def evades(drops: list[float] | np.ndarray, threshold: float) -> bool:
    """True when the mean drop reaches ``threshold`` and every seed shows a drop above zero."""
    d = np.asarray(drops, dtype="float64")
    return bool(d.size and np.mean(d) >= threshold - _EPS and np.min(d) > 0)


def rank_results(results: pd.DataFrame) -> pd.DataFrame:
    """Order by mean recall drop, largest first, then by id. Nothing else ranks."""
    out = results.sort_values(["recall_drop_mean", "id"], ascending=[False, True], kind="stable", na_position="last")
    out = out.reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def _render_changes(scenario: str, changes: Mapping[str, float]) -> str:
    default = SimConfig(scenario=scenario)
    return "; ".join(f"{k}: {getattr(default, k):g} → {v:g}" for k, v in changes.items())


RESULT_COLUMNS = [
    "rank", "id", "proposer", "scenario", "changes", "description", "n_fraud_test", "recall_baseline", "recall_variant",
    "recall_drop_mean", "recall_drop_min", "recall_drop_max", "drop_main_typology", "no_effect", "evades",
]  # fmt: skip


def run_r6(
    proposers: Mapping[str, Proposer], cfg: R6Config | None = None, *, detectors: Mapping[str, Any] | None = None
) -> R6Report:
    """Fit or take a detector per scenario, validate every proposal, render the accepted ones and rank the drops."""
    cfg = cfg or R6Config()
    brows: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    spread: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    for sc in cfg.scenarios:
        if detectors is not None and sc in detectors:
            det = detectors[sc]
        else:
            train = make(sc, seed=cfg.train_seed, n_events=cfg.n_events)
            det = fit_detector(train, seed=cfg.train_seed, train_frac=cfg.train_frac)
        names[sc] = str(getattr(det, "name", type(det).__name__))
        base = {s: baseline_run(det, sc, cfg, s) for s in cfg.seeds}
        for s, b in base.items():
            brows.append({"scenario": sc, "seed": s, "n_fraud_test": b.n_fraud_test, "recall": b.recall})
        rec = [b.recall for b in base.values()]
        spread.append({"scenario": sc, "recall_min": min(rec), "recall_max": max(rec), "spread": max(rec) - min(rec)})
        measured: dict[tuple, dict[str, Any]] = {}
        for pname, propose in proposers.items():
            seen: set[tuple] = set()
            for n, raw in enumerate(propose(sc, cfg), 1):
                v, problems = validate_variant(raw, sc)
                if v is not None:
                    key = tuple(sorted(v.changes.items()))
                    if key in seen:
                        v, problems = None, ["duplicate"]
                    seen.add(key)
                if v is None:
                    rejected.append(
                        {"proposer": pname, "scenario": sc, "raw": json.dumps(raw, default=str), "problems": "; ".join(problems)}
                    )
                    continue
                v = replace(v, id=f"{sc}/{pname}/{n}", proposer=pname)
                if key not in measured:
                    measured[key] = recall_drop(det, sc, v.changes, cfg, base)
                m = measured[key]
                d = m["drops"]
                rows.append(
                    {
                        "id": v.id, "proposer": pname, "scenario": sc, "changes": _render_changes(sc, v.changes),
                        "description": v.description, "n_fraud_test": m["n_fraud_test"],
                        "recall_baseline": float(np.nanmean(rec)), "recall_variant": m["recall_variant"],
                        "recall_drop_mean": float(np.mean(d)), "recall_drop_min": float(np.min(d)),
                        "recall_drop_max": float(np.max(d)), "drop_main_typology": m["drop_main_typology"],
                        "no_effect": m["no_effect"], "evades": evades(d, cfg.evasion_drop),
                    }
                )  # fmt: skip
    results = rank_results(pd.DataFrame(rows, columns=[c for c in RESULT_COLUMNS if c != "rank"]))[RESULT_COLUMNS]
    return R6Report(
        names,
        pd.DataFrame(brows, columns=["scenario", "seed", "n_fraud_test", "recall"]),
        results,
        pd.DataFrame(rejected, columns=["proposer", "scenario", "raw", "problems"]),
        [f"evasion threshold {cfg.evasion_drop:g} is illustrative", f"seeds {list(cfg.seeds)}, budget {cfg.budget:g}"],
        pd.DataFrame(spread, columns=["scenario", "recall_min", "recall_max", "spread"]),
    )
