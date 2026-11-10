"""fraudkernel.algogen: Algogen™ recipes for fraud. A model proposes; deterministic code decides.

Needs the optional ``llm`` extra only for live model calls; replaying the shipped cassettes works
with the core install and no API key.
"""

from __future__ import annotations

from pathlib import Path

from .features import (
    FeatureReport,
    FeatureSpec,
    check_point_in_time,
    compile_feature,
    grid_feature_proposer,
    llm_feature_proposer,
    parse_spec,
    run_feature_guard,
    scripted_bad_feature_proposer,
)
from .llm import (
    BudgetExceeded,
    Cassette,
    CassetteMiss,
    LLMClient,
    LLMError,
    LLMResponse,
    MissingCredentials,
    extract_json,
)
from .recipes import Recipe, list_recipes
from .rules import (
    GateReport,
    ProposerContext,
    Rule,
    RuleError,
    enumerator_proposer,
    llm_proposer,
    parse_rule,
    run_gate,
    scripted_bad_proposer,
)
from .scenarios import CaseResult, ScenarioProposal, propose_scenario, render_case, validate_scenario

CASSETTE_DIR = Path(__file__).parent / "cassettes"

__all__ = [
    "CASSETTE_DIR", "BudgetExceeded", "Cassette", "CassetteMiss", "CaseResult", "FeatureReport", "FeatureSpec",
    "GateReport", "LLMClient", "LLMError", "LLMResponse", "MissingCredentials", "ProposerContext", "Recipe",
    "Rule", "RuleError", "ScenarioProposal", "check_point_in_time", "compile_feature", "enumerator_proposer",
    "extract_json", "grid_feature_proposer", "list_recipes", "llm_feature_proposer", "llm_proposer", "parse_rule",
    "parse_spec", "propose_scenario", "render_case", "run_feature_guard", "run_gate", "scripted_bad_feature_proposer",
    "scripted_bad_proposer", "validate_scenario",
]  # fmt: skip
