"""A1: typed contracts round-trip, reject unknown fields, cover FEATURE_COLUMNS and export JSON Schema."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import pytest
from pydantic import ValidationError

from fraudkernel import FEATURE_COLUMNS, TRUTH_COLUMNS, make
from fraudkernel.schema import (
    EXTRA_FEATURE_COLUMNS,
    RAIL_NAMES,
    V1_METRICS,
    V2_METRICS,
    Event,
    ExperimentConfig,
    ReasonCode,
    Requirements,
    ResultRecord,
    SchemaError,
    Score,
    events_to_frame,
    json_schemas,
    validate_frame,
)
from fraudkernel.sim.common import RAILS

CFG = {
    "name": "t",
    "benchmark": "fk-bench-v2",
    "scenarios": ["cnp_card_testing"],
    "seeds": [0, 1],
    "n_events": 5000,
    "detector": {"name": "gradient_boosting", "params": {"seed": 1}},
    "metrics": ["recall_at_budget", "recall_at_fpr_0.01"],
}


def _event(**kw):
    base = dict(event_id=1, event_time=datetime(2024, 1, 2, 3, 4, 5), account_id=7, event_type="payment", rail="ach", amount=12.5)
    return Event(**{**base, **kw})


def test_event_round_trip_and_defaults():
    e = _event(extra={"geo_km": 3.5, "category": 4})
    assert Event.model_validate_json(e.model_dump_json()) == e
    assert (e.device_id, e.ip_id, e.counterparty_id, e.counterparty_type) == (-1, -1, -1, "none")


def test_score_and_reason_code_round_trip():
    s = Score(event_id=1, score=0.5, reasons=[ReasonCode(code="R1", feature="amount", contribution=0.2)], model_version="m1")
    assert Score.model_validate_json(s.model_dump_json()) == s


@pytest.mark.parametrize(
    "build",
    [
        lambda: _event(surprise=1),
        lambda: Score(event_id=1, score=1.0, model_version="m", oops=1),
        lambda: ReasonCode(code="a", feature="b", contribution=1.0, why="x"),
        lambda: Requirements(gpu=True),
        lambda: ExperimentConfig(**{**CFG, "typo": 1}),
        lambda: ExperimentConfig(**{**CFG, "detector": {"name": "x", "param": {}}}),
    ],
)
def test_unknown_fields_are_rejected(build):
    with pytest.raises(ValidationError):
        build()


def test_event_validation():
    with pytest.raises(ValidationError):
        _event(amount=-1)
    with pytest.raises(ValidationError):
        _event(rail="pigeon")


def test_every_feature_column_is_an_event_field_or_extra():
    fields = set(Event.model_fields)
    uncovered = [c for c in FEATURE_COLUMNS if c not in fields and c not in EXTRA_FEATURE_COLUMNS]
    assert not uncovered, f"FEATURE_COLUMNS grew: map {uncovered} to an Event field or EXTRA_FEATURE_COLUMNS"
    assert not set(EXTRA_FEATURE_COLUMNS) & fields
    assert set(RAIL_NAMES) == set(RAILS)


def test_experiment_config_metrics_and_benchmark_rules():
    cfg = ExperimentConfig(**CFG)
    assert len(cfg.sha256()) == 64 and cfg.sha256() == ExperimentConfig(**CFG).sha256()
    assert ExperimentConfig(**{**CFG, "seeds": [0, 2]}).sha256() != cfg.sha256()
    with pytest.raises(ValidationError, match="unknown metric"):
        ExperimentConfig(**{**CFG, "metrics": ["accuracy"]})
    with pytest.raises(ValidationError, match="fk-bench-v1 measures only"):
        ExperimentConfig(**{**CFG, "benchmark": "fk-bench-v1"})
    with pytest.raises(ValidationError):
        ExperimentConfig(**{**CFG, "metrics": ["pr_auc", "pr_auc"]})
    assert set(V1_METRICS) < set(V2_METRICS)


def test_config_from_yaml(tmp_path):
    import yaml

    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(CFG))
    assert ExperimentConfig.from_yaml(p) == ExperimentConfig(**CFG)
    p.write_text("- just\n- a list\n")
    with pytest.raises(SchemaError):
        ExperimentConfig.from_yaml(p)
    p.write_text("a: [unclosed")
    with pytest.raises(SchemaError):
        ExperimentConfig.from_yaml(p)


def test_json_schemas_are_valid_json_with_expected_keys():
    schemas = json_schemas()
    assert set(schemas) == {
        "Event", "Score", "ReasonCode", "Requirements", "ExperimentConfig", "ResultRecord",
        "EntityAttribute", "AccountOpening", "LedgerEntry", "CreditLine",
        "AgentToolProposal", "AgentTelemetryContext", "AgentRiskResponse",
    }  # fmt: skip
    for name, sch in schemas.items():
        again = json.loads(json.dumps(sch))
        assert again == sch and "properties" in sch and sch.get("additionalProperties") is False, name


def test_result_record_nan_becomes_null_and_round_trips():
    from fraudkernel.schema import MetricValue

    m = MetricValue(estimate=float("nan"), lo=float("nan"), hi=0.5, n_valid=3)
    assert m.estimate is None and m.lo is None and m.hi == 0.5
    with pytest.raises(ValidationError):
        ResultRecord.model_validate({"schema_version": 1})


@pytest.fixture(scope="module")
def world():
    return make("cnp_card_testing", seed=0, n_events=3000)


def test_validate_frame_roles(world):
    obs = make("cnp_card_testing", seed=0, n_events=3000, view="observable")
    validate_frame(obs, "observable")
    with pytest.raises(SchemaError, match="must not appear"):
        validate_frame(world, "observable")
    base = world[["event_id", *FEATURE_COLUMNS]].copy()
    validate_frame(base, "test")
    train = base.assign(label_as_of=0)
    validate_frame(train, "train")
    with pytest.raises(SchemaError, match="missing column"):
        validate_frame(base, "train")
    with pytest.raises(SchemaError, match="label_as_of"):
        validate_frame(train, "test")
    with pytest.raises(SchemaError, match="0 or 1"):
        validate_frame(base.assign(label_as_of=2), "train")
    with pytest.raises(SchemaError, match="is_fraud"):
        validate_frame(base.assign(is_fraud=1), "test")
    bad = base.copy()
    bad["amount"] = -1.0
    bad["event_time"] = "x"
    bad["account_id"] = 1.5
    bad = pd.concat([bad, bad.iloc[:1]])
    with pytest.raises(SchemaError) as ei:
        validate_frame(bad, "test")
    for frag in ("amount", "event_time", "account_id", "duplicates"):
        assert frag in str(ei.value)
    with pytest.raises(SchemaError, match="unknown frame role"):
        validate_frame(base, "oops")  # type: ignore[arg-type]
    assert not set(TRUTH_COLUMNS) & set(base.columns)


def test_events_to_frame_round_trip():
    e = _event(extra={"geo_km": 3.5, "legacy_score": 0.2, "not_a_column": 1})
    f = events_to_frame([e])
    assert list(f.columns) == ["event_id", *FEATURE_COLUMNS]
    assert f.loc[0, "geo_km"] == 3.5 and f.loc[0, "amount"] == 12.5 and pd.api.types.is_datetime64_any_dtype(f["event_time"])
