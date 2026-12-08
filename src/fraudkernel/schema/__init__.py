"""Typed contracts: events, scores, reason codes, detector requirements, experiment configs and result records."""

from __future__ import annotations

import json
from typing import Any

from .agent_bridge import (
    TOOL_EVENT_TYPES,
    TOOL_RAILS,
    AgentRiskResponse,
    AgentTelemetryContext,
    AgentToolProposal,
    deterministic_int_id,
    proposal_to_event,
)
from .errors import SchemaError
from .frames import Role, events_to_frame, validate_frame
from .links import shared_attribute_groups
from .models import (
    ATTRIBUTE_NAMES,
    BENCHMARKS,
    COUNTERPARTY_TYPES,
    EVENT_STATUSES,
    EVENT_TYPES,
    EXTRA_FEATURE_COLUMNS,
    RAIL_NAMES,
    STAT_METRICS,
    TIMING_METRICS,
    V1_METRICS,
    V2_METRICS,
    AccountOpening,
    CiSpec,
    CodeRecord,
    CreditLine,
    DatasetRecord,
    DetectorRecord,
    DetectorSpec,
    EntityAttribute,
    EnvironmentRecord,
    Event,
    ExperimentConfig,
    FeaturesSpec,
    LatencySpec,
    LedgerEntry,
    MetricValue,
    ReasonCode,
    Requirements,
    ResultRecord,
    RowRecord,
    Score,
    SummaryValue,
    TimingRow,
    hash_attribute,
)

__all__ = [
    "ATTRIBUTE_NAMES",
    "BENCHMARKS",
    "COUNTERPARTY_TYPES",
    "EVENT_STATUSES",
    "EVENT_TYPES",
    "EXTRA_FEATURE_COLUMNS",
    "RAIL_NAMES",
    "STAT_METRICS",
    "TIMING_METRICS",
    "TOOL_EVENT_TYPES",
    "TOOL_RAILS",
    "V1_METRICS",
    "V2_METRICS",
    "AccountOpening",
    "AgentRiskResponse",
    "AgentTelemetryContext",
    "AgentToolProposal",
    "CiSpec",
    "CodeRecord",
    "CreditLine",
    "DatasetRecord",
    "DetectorRecord",
    "DetectorSpec",
    "EntityAttribute",
    "EnvironmentRecord",
    "Event",
    "ExperimentConfig",
    "FeaturesSpec",
    "LatencySpec",
    "LedgerEntry",
    "MetricValue",
    "ReasonCode",
    "Requirements",
    "ResultRecord",
    "Role",
    "RowRecord",
    "SchemaError",
    "Score",
    "SummaryValue",
    "TimingRow",
    "deterministic_int_id",
    "events_to_frame",
    "hash_attribute",
    "json_schemas",
    "proposal_to_event",
    "shared_attribute_groups",
    "validate_frame",
]

_PUBLIC = {
    "Event": Event,
    "EntityAttribute": EntityAttribute,
    "AccountOpening": AccountOpening,
    "LedgerEntry": LedgerEntry,
    "CreditLine": CreditLine,
    "Score": Score,
    "ReasonCode": ReasonCode,
    "Requirements": Requirements,
    "ExperimentConfig": ExperimentConfig,
    "ResultRecord": ResultRecord,
    "AgentToolProposal": AgentToolProposal,
    "AgentTelemetryContext": AgentTelemetryContext,
    "AgentRiskResponse": AgentRiskResponse,
}


def json_schemas() -> dict[str, dict[str, Any]]:
    """The JSON Schema of each public contract, keyed by model name."""
    return {name: json.loads(json.dumps(m.model_json_schema())) for name, m in _PUBLIC.items()}
