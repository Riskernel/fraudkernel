"""Typed contracts: one event, one score, a detector's data needs, an experiment config and a result record.

Every model forbids unknown fields, so a typo in a config or a stray field in a result fails loudly. ``json_schemas()``
exports the JSON Schema of each one (the same files an API or an agent reads).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import SchemaError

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
    "V1_METRICS",
    "V2_METRICS",
    "AccountOpening",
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
    "RowRecord",
    "Score",
    "SummaryValue",
    "TimingRow",
    "hash_attribute",
]

Rail = Literal["card_cnp", "instant", "ach", "wire", "wallet"]
RAIL_NAMES: tuple[str, ...] = ("card_cnp", "instant", "ach", "wire", "wallet")  # a test pins this to the simulator's RAILS
BENCHMARKS: tuple[str, ...] = ("fk-bench-v1", "fk-bench-v2")
V1_METRICS: tuple[str, ...] = ("recall_at_budget", "dollar_recall", "pr_auc", "case_recall")
V2_STAT_EXTRA: tuple[str, ...] = (
    "recall_at_fpr_0.001",
    "recall_at_fpr_0.01",
    "drift_degradation",
    "reason_code_coverage",
    "reason_code_stability",
)
TIMING_METRICS: tuple[str, ...] = ("score_median_us", "score_p99_us")
STAT_METRICS: tuple[str, ...] = (*V1_METRICS, *V2_STAT_EXTRA)
V2_METRICS: tuple[str, ...] = (*STAT_METRICS, *TIMING_METRICS)
EventStatus = Literal["approved", "declined", "reversed", "pending", "returned"]
EVENT_STATUSES: tuple[str, ...] = ("approved", "declined", "reversed", "pending", "returned")
# The canonical event_type names. Event.event_type stays an open string so a new source can add its own; these are the
# names the simulator and the detectors in this package know. The first group is what the simulator emits today.
EVENT_TYPES: tuple[str, ...] = (
    "purchase", "transfer", "login", "login_failed", "payout_change", "withdrawal", "deposit", "signup", "promo_redeem",
    "referral_bonus", "cashout", "payment", "limit_increase", "refund", "driver_payout",
    # money movement and its follow-ups
    "auth", "payout", "deposit_return", "dispute", "chargeback", "reversal",
    # account lifecycle and changes
    "account_open", "beneficiary_add", "payout_method_change", "credential_change", "credit_limit_change",
    # value moving between wallets, exchanges and banks
    "onramp", "offramp", "wallet_transfer",
    # reconciliation
    "ledger_entry", "bank_balance_snapshot",
    # state changes, checks and applications
    "status_change", "verification", "promo_claim", "loan_application", "screening_hit",
)  # fmt: skip
# The canonical counterparty_type names: the simulator's, plus wallets, exchanges and bank accounts.
COUNTERPARTY_TYPES: tuple[str, ...] = (
    "none", "merchant", "account", "external", "payout_method", "promo", "wallet", "exchange", "bank_account",
)  # fmt: skip
# Identity attribute names an account opening commonly carries. EntityAttribute.name stays an open string.
ATTRIBUTE_NAMES: tuple[str, ...] = (
    "phone", "email", "address", "device", "document_number", "document_image", "tax_id", "date_of_birth", "ip",
    "registration_id", "employer_id", "payee",
)  # fmt: skip
# FEATURE_COLUMNS that are not Event fields travel in Event.extra under their own names.
EXTRA_FEATURE_COLUMNS: tuple[str, ...] = ("category", "geo_km", "session_sec", "referrer_id", "legacy_score")


def _nan_to_none(v: Any) -> Any:
    return None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v


# Bounds an event must stay inside. Ids stay exact through a float64 column up to 2**53; times are a plausible calendar range
# (a year-1 or year-9999 time breaks pandas and every later feature); an amount beyond 1e15 is not money.
MAX_ID = 2**53
MAX_AMOUNT = 1e15
_TIME_MIN = datetime(1970, 1, 1, tzinfo=timezone.utc)
_TIME_MAX = datetime(2200, 1, 1, tzinfo=timezone.utc)
_BoundedId = Annotated[int, Field(ge=-MAX_ID, le=MAX_ID)]


def _check_time(v: datetime) -> datetime:
    """Refuse a time outside 1970 to 2200 (a naive time counts as UTC)."""
    aware = v if v.tzinfo is not None else v.replace(tzinfo=timezone.utc)
    try:
        inside = _TIME_MIN <= aware < _TIME_MAX
    except OverflowError:
        inside = False
    if not inside:
        raise ValueError("time must be between 1970-01-01 and 2200-01-01")
    return v


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Event(_Model):
    """One observable event, the typed form of the simulator's column list (``FEATURE_COLUMNS`` plus ``event_id``)."""

    event_id: _BoundedId
    event_time: datetime
    account_id: _BoundedId
    device_id: _BoundedId = -1
    ip_id: _BoundedId = -1
    counterparty_id: _BoundedId = -1
    counterparty_type: str = "none"
    event_type: str
    rail: Rail
    amount: float = Field(ge=0, le=MAX_AMOUNT, allow_inf_nan=False)
    extra: dict[str, float | int | str | None] = Field(default_factory=dict)
    # Optional context. Each defaults to None, so a table that never had these columns still validates.
    related_event_id: _BoundedId | None = None  # the payment a refund, dispute, return or reversal refers to
    status: EventStatus | None = None
    available_time: datetime | None = None  # when deposited funds become usable (a hold ends)
    currency: str | None = None
    channel: str | None = None

    @field_validator("event_time", "available_time")
    @classmethod
    def _plausible_time(cls, v: datetime | None) -> datetime | None:
        return v if v is None else _check_time(v)

    @field_validator("extra")
    @classmethod
    def _finite_extra(cls, v: dict[str, float | int | str | None]) -> dict[str, float | int | str | None]:
        for k, x in v.items():
            if isinstance(x, float) and not math.isfinite(x):
                raise ValueError(f"extra[{k!r}] must be a finite number")
        return v


_HEX = re.compile(r"^[0-9a-f]{16,128}$")


class EntityAttribute(_Model):
    """One identity attribute of an entity, held as a hash (phone, email, address, device, document number, ...).

    Raw personal data never goes in: ``value_hash`` must be a lowercase hex digest, so the same value on two entities
    gives the same hash and therefore a link, while the value itself stays out of the data.
    """

    entity_type: str
    entity_id: int
    name: str
    value_hash: str
    first_seen: datetime

    @field_validator("value_hash")
    @classmethod
    def _hashed(cls, v: str) -> str:
        if not _HEX.match(v):
            raise ValueError("value_hash must be a lowercase hex digest (16 to 128 characters), never the raw value")
        return v


def hash_attribute(name: str, value: str) -> str:
    """SHA-256 hex digest of one attribute value, salted with its name so a phone and an email never collide."""
    return hashlib.sha256(f"{name}\x1f{value.strip().lower()}".encode()).hexdigest()


class AccountOpening(_Model):
    """An account opening with the identity attributes given at signup (as hashes)."""

    account_id: int
    event_time: datetime
    attributes: list[EntityAttribute] = Field(default_factory=list)
    product: str | None = None
    extra: dict[str, float | int | str | None] = Field(default_factory=dict)


class LedgerEntry(_Model):
    """One reconciliation entry: what the books say (``ledger``) or what the bank says (``bank``) for a reference."""

    entry_id: int
    event_time: datetime
    account_id: int
    amount: float
    side: Literal["ledger", "bank"]
    reference: str | None = None


class CreditLine(_Model):
    """A credit line observed at a time: the limit and the balance drawn against it."""

    account_id: int
    event_time: datetime
    limit: float = Field(ge=0)
    balance: float


class ReasonCode(_Model):
    """One reason a score is high: a stable code, the feature behind it and its contribution to the score."""

    code: str
    feature: str
    contribution: float
    description: str | None = None


class Score(_Model):
    """A detector's answer for one event."""

    event_id: int
    score: float
    reasons: list[ReasonCode] = Field(default_factory=list)
    model_version: str
    policy_version: str | None = None
    latency_us: float | None = None


class Requirements(_Model):
    """Which views a detector needs. ``columns`` names extra raw columns it asks to see (checked against leakage)."""

    features: bool = True
    graph: bool = False
    sequences: bool = False
    labels: bool = True
    columns: tuple[str, ...] = ()


class DetectorSpec(_Model):
    """A registered detector name and its constructor parameters."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class FeaturesSpec(_Model):
    """How the harness builds the feature table a detector receives."""

    kind: Literal["pit", "raw"] = "pit"
    include_raw: bool = True
    use_labels: bool = True


class CiSpec(_Model):
    """Percentile bootstrap settings."""

    n_boot: int = Field(default=200, ge=1)


class LatencySpec(_Model):
    """How many single events are timed."""

    n_events: int = Field(default=200, ge=1)


class ExperimentConfig(_Model):
    """A flat experiment file: which benchmark, which scenarios and seeds, which detector, which metrics."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    benchmark: Literal["fk-bench-v1", "fk-bench-v2"]
    scenarios: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    n_events: int = Field(ge=1000)
    detector: DetectorSpec
    features: FeaturesSpec = Field(default_factory=FeaturesSpec)
    metrics: list[str] = Field(min_length=1)
    ci: CiSpec = Field(default_factory=CiSpec)
    latency: LatencySpec = Field(default_factory=LatencySpec)

    @field_validator("metrics")
    @classmethod
    def _known_metrics(cls, v: list[str]) -> list[str]:
        bad = [m for m in v if m not in V2_METRICS]
        if bad:
            raise ValueError(f"unknown metric(s) {bad}; known: {list(V2_METRICS)}")
        if len(set(v)) != len(v):
            raise ValueError("metrics must not repeat")
        return v

    @model_validator(mode="after")
    def _metrics_fit_benchmark(self) -> ExperimentConfig:
        if self.benchmark == "fk-bench-v1":
            extra = [m for m in self.metrics if m not in V1_METRICS]
            if extra:
                raise ValueError(f"fk-bench-v1 measures only {list(V1_METRICS)}; got {extra}. Use fk-bench-v2")
        return self

    def canonical_json(self) -> str:
        """The config as sorted, compact JSON: the text its hash is taken over."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        """SHA-256 hex digest of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Read and validate a YAML experiment file."""
        try:
            data = yaml.safe_load(Path(path).read_text())
        except yaml.YAMLError as exc:
            raise SchemaError(f"{path}: not valid YAML ({exc})") from exc
        if not isinstance(data, dict):
            raise SchemaError(f"{path}: an experiment file is a mapping of settings")
        return cls.model_validate(data)


class MetricValue(_Model):
    """A metric estimate with its percentile bootstrap interval. All three are null when the metric is not defined."""

    estimate: float | None = None
    lo: float | None = None
    hi: float | None = None
    n_valid: int = 0

    _clean = field_validator("estimate", "lo", "hi", mode="before")(_nan_to_none)


class SummaryValue(_Model):
    """Across seeds: mean, standard deviation and a percentile bootstrap interval of the mean."""

    mean: float | None = None
    sd: float | None = None
    lo: float | None = None
    hi: float | None = None

    _clean = field_validator("mean", "sd", "lo", "hi", mode="before")(_nan_to_none)


class RowRecord(_Model):
    """One scenario and seed."""

    scenario: str
    seed: int
    metrics: dict[str, MetricValue]
    test_rows: int
    test_fraud: int
    test_cases: int


class DetectorRecord(_Model):
    """The detector as configured."""

    name: str
    params: dict[str, Any]
    version: str


class DatasetRecord(_Model):
    """What the detector was run on. ``full_spec`` is true when scenarios, seeds and size equal the benchmark's frozen spec."""

    kind: Literal["sim"]
    scenarios: list[str]
    n_events: int
    seeds: list[int]
    full_spec: bool


class CodeRecord(_Model):
    """Code version: package version and, when the tree is a git checkout, its commit."""

    fraudkernel_version: str
    git_sha: str | None = None


class EnvironmentRecord(_Model):
    """Interpreter and library versions."""

    python: str
    platform: str
    numpy: str
    pandas: str
    sklearn: str
    lightgbm: str | None = None


class TimingRow(_Model):
    """Wall-clock figures for one scenario and seed. They vary run to run and live apart from the deterministic part."""

    scenario: str
    seed: int
    score_median_us: float | None = None
    score_p99_us: float | None = None
    fit_seconds: float | None = None

    _clean = field_validator("score_median_us", "score_p99_us", "fit_seconds", mode="before")(_nan_to_none)


class ResultRecord(_Model):
    """The result file of one run. Everything except ``timing`` is deterministic for a config, code version and library set."""

    schema_version: int = 1
    benchmark: Literal["fk-bench-v1", "fk-bench-v2"]
    config_name: str
    config_sha256: str
    detector: DetectorRecord
    dataset: DatasetRecord
    rows: list[RowRecord]
    summary: dict[str, dict[str, SummaryValue]]
    code: CodeRecord
    environment: EnvironmentRecord
    timing: list[TimingRow]

    def _dump(self, exclude: set[str] | None = None) -> str:
        data = self.model_dump(mode="json", exclude=exclude)
        return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"

    def to_json(self) -> str:
        """The whole record as sorted, indented JSON."""
        return self._dump()

    def deterministic_json(self) -> str:
        """The record without the timing block: two runs of one config must give identical text."""
        return self._dump({"timing"})
