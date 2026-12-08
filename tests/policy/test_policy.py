"""The policy bundle: data only, strict, and the demo bundle that ships."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from fraudkernel.detectors.baselines import HandRules
from fraudkernel.explain import ReasonTable
from fraudkernel.policy import (
    MAX_BUNDLE_BYTES,
    Decision,
    PolicyBundle,
    PolicyError,
    demo_policy_path,
    load_demo_policy,
    load_policy,
)

GOOD = {
    "version": "t-1",
    "decisions": [{"min_score": 0.8, "action": "decline"}, {"min_score": 0.5, "action": "review"}],
    "rule_params": {"velocity_1h": 4, "big_amount": 250.5},
    "reason_codes": [{"pattern": "_cnt_1h$", "code": "VEL", "description": "fast"}],
}


def _write(tmp_path: Path, data, name: str = "policy.yaml") -> Path:
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data) if not isinstance(data, str) else data, encoding="utf-8")
    return p


def test_valid_file_and_directory_load(tmp_path):
    p = _write(tmp_path, GOOD)
    for target in (p, tmp_path):
        b = load_policy(target)
        assert isinstance(b, PolicyBundle)
        assert b.version == "t-1" and b.default_action == "approve"
        assert b.rule_params == {"velocity_1h": 4, "big_amount": 250.5}
    assert isinstance(b.reason_table(), ReasonTable)
    assert b.reason_table().lookup("account_id_cnt_1h") == ("VEL", "fast")


def test_decide_boundaries(tmp_path):
    b = load_policy(_write(tmp_path, GOOD))
    assert b.decide(0.8) == Decision(action="decline", threshold=0.8)
    assert b.decide(0.7999999) == Decision(action="review", threshold=0.5)
    assert b.decide(0.5) == Decision(action="review", threshold=0.5)
    assert b.decide(0.4999999) == Decision(action="approve", threshold=None)
    assert b.decide(-3).action == "approve"
    assert b.decide(1e9).action == "decline"
    assert b.decide(math.inf).action == "decline"
    with pytest.raises(ValueError):
        b.decide(float("nan"))


def test_no_decisions_means_default_action(tmp_path):
    b = load_policy(_write(tmp_path, {"version": "v", "default_action": "review"}))
    assert b.decide(5.0) == Decision(action="review", threshold=None)


@pytest.mark.parametrize(
    "patch",
    [
        {"surprise": 1},  # unknown top-level key
        {"decisions": [{"min_score": 0.5, "action": "review", "when": "amount > 3"}]},  # unknown nested key
        {"decisions": [{"min_score": 0.5, "action": "review"}, {"min_score": 0.8, "action": "decline"}]},  # ascending
        {"decisions": [{"min_score": 0.5, "action": "review"}, {"min_score": 0.5, "action": "decline"}]},  # equal
        {"decisions": [{"min_score": 0.5, "action": "block"}]},  # bad action
        {"default_action": "block"},
        {"version": 1.0},  # not a string
        {"version": ""},
        {"version": "a b"},
        {"version": "x" * 65},
        {"rule_params": {"a": "five"}},
        {"rule_params": {"a": True}},
        {"rule_params": {"a": {"b": 1}}},
        {"rule_params": {"a": float("inf")}},
        {"decisions": [{"min_score": float("nan"), "action": "review"}]},
        {"reason_codes": [{"pattern": "(", "code": "X"}]},
        {"reason_codes": [{"pattern": "a", "code": ""}]},
        {"reason_codes": [{"pattern": "a"}]},
    ],
)
def test_bad_bundles_are_rejected(tmp_path, patch):
    data = {**GOOD, **patch}
    with pytest.raises(PolicyError):
        load_policy(_write(tmp_path, yaml.safe_dump(data)))


def test_missing_version_and_bad_shapes(tmp_path):
    with pytest.raises(PolicyError):
        load_policy(_write(tmp_path, {"decisions": []}))
    with pytest.raises(PolicyError):
        load_policy(_write(tmp_path, "- just\n- a list\n"))
    with pytest.raises(PolicyError):
        load_policy(_write(tmp_path, "a: [unclosed\n"))
    with pytest.raises(PolicyError):
        load_policy(tmp_path / "nope.yaml")
    with pytest.raises(PolicyError):
        load_policy(tmp_path)  # a directory without policy.yaml


def test_python_tags_are_not_executed(tmp_path):
    with pytest.raises(PolicyError):
        load_policy(_write(tmp_path, "version: !!python/object/apply:os.getcwd []\n"))


def test_size_cap(tmp_path):
    big = "version: v\n# " + "x" * MAX_BUNDLE_BYTES + "\n"
    with pytest.raises(PolicyError, match="limit"):
        load_policy(_write(tmp_path, big))


def test_demo_bundle_loads_and_feeds_the_rules_and_the_table():
    assert demo_policy_path().is_file()
    b = load_demo_policy()
    assert b.version == "demo-1"
    assert [d.action for d in b.decisions] == ["decline", "step_up", "review"]
    assert b.decide(0.95).action == "decline" and b.decide(0.1).action == "approve"
    rules = HandRules(**b.rule_params)  # the bundle keys are the constructor arguments
    assert rules.velocity_1h == 5
    t = b.reason_table()
    assert t.lookup("account_id_cnt_1h")[0] == "EVENT_COUNT_1H"
    assert t.lookup("device_id_cnt_30d")[0] == "EVENT_COUNT"
    assert t.lookup("rail_ach")[0] == "RAIL_ACH"


def test_the_bundle_model_has_no_expression_fields():
    # data only: every field is a number, a fixed action name, a version string or a feature-name pattern
    assert set(PolicyBundle.model_fields) == {"version", "decisions", "default_action", "rule_params", "reason_codes"}


# ---- B4: a reason description must be true of the row it is shown for -----------------------------------------------
# A tree contribution is positive when a feature pushes the score up; that does not mean the value is high. So the table
# may only claim a direction its feature value really has. The replay below builds its own demo world (public sim, feature
# and detector calls) and checks every emitted reason's wording against the value it was emitted for.

_UP = ("above", "many", "large", "high", "more", "long", "big", "far ")
_DOWN = ("very little", "little", "few", "low", "less", "short", "rapid", "small", "fast")


def _claimed_direction(description: str | None) -> int:
    """+1 if the description says the value is high, -1 if it says low, 0 if it claims no direction."""
    text = (description or "").lower()
    up, down = any(w in text for w in _UP), any(w in text for w in _DOWN)
    assert not (up and down), f"a description claims both directions: {description!r}"
    return 1 if up else -1 if down else 0


def _violations(table, reasons, X) -> tuple[list[str], int]:
    """(descriptions contradicted by their row's value, number of reasons checked with a directional claim)."""
    import numpy as np

    ref = {c: (1.0 if c.endswith("_amt_ratio") else float(np.nanmedian(X[c].to_numpy("float64")))) for c in X.columns}
    bad: list[str] = []
    checked = 0
    for i, row in enumerate(reasons):
        for r in row:
            d = _claimed_direction(r.description)
            if d == 0:
                continue
            checked += 1
            v = float(X[r.feature].iloc[i])
            if not (v == v) or (d > 0 and not v > ref[r.feature]) or (d < 0 and not v < ref[r.feature]):
                bad.append(f"{r.code}: {r.description!r} for {r.feature}={v}")
    return bad, checked


@pytest.fixture(scope="module")
def demo_replay():
    pytest.importorskip("lightgbm")
    import numpy as np

    from fraudkernel import sim
    from fraudkernel.columns import FEATURE_COLUMNS
    from fraudkernel.detectors import ScoreView, TrainView
    from fraudkernel.detectors import get as get_detector
    from fraudkernel.explain import explain_detector
    from fraudkernel.features import build_features

    df = sim.make("cnp_card_testing", seed=1, n_events=3000, view="observable")
    y = sim.labels_as_of(df, df["event_time"].max())
    keep = y.notna().to_numpy()
    frame = df.loc[keep, ["event_id", *FEATURE_COLUMNS]].reset_index(drop=True)
    X = build_features(frame, use_labels=False, include_raw=False)
    det = get_detector("gradient_boosting")
    det.fit(
        TrainView(events=frame, labels=y[keep].to_numpy().astype(int), X=X, cutoff=float(frame["event_time"].max().timestamp()))
    )
    view = ScoreView(events=frame, X=X)

    def explain(table):
        return explain_detector(det, view, top_k=3, table=table)

    assert np.isfinite(X.select_dtypes("number").to_numpy("float64")).any()
    return explain, X


def test_demo_reason_descriptions_are_true_of_the_replayed_rows(demo_replay):
    explain, X = demo_replay
    table = load_demo_policy().reason_table()
    reasons = explain(table)
    assert any(r for row in reasons for r in row), "the replay emitted no reasons, so nothing was checked"
    bad, _ = _violations(table, reasons, X)
    assert not bad, f"{len(bad)} reason descriptions contradict their row; first: {bad[:3]}"


def test_the_replay_check_catches_a_directional_claim(demo_replay):
    # not vacuous: the ratio feature does produce reasons with a ratio at or below 1 (or missing), so a description that
    # says "above the usual amount" is false for them, and the checker sees it
    explain, X = demo_replay
    table = ReasonTable(
        [{"pattern": "_amt_ratio$", "code": "AMOUNT_JUMP", "description": "Amount is far above the usual amount"}]
    )
    reasons = explain(table)
    ratio_rows = [
        (r.feature, float(X[r.feature].iloc[i])) for i, row in enumerate(reasons) for r in row if r.code == "AMOUNT_JUMP"
    ]
    assert ratio_rows and any(not (v > 1.0) for _, v in ratio_rows)
    bad, checked = _violations(table, reasons, X)
    assert checked and bad


def test_demo_descriptions_name_a_quantity_without_a_direction():
    for rule in load_demo_policy().reason_codes:
        assert rule.description, rule.code
        assert _claimed_direction(rule.description) == 0, f"{rule.code} claims a direction: {rule.description!r}"
        assert "contributed" in rule.description, rule.code
