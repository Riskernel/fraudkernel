"""Registry: names, factories, entry-point discovery that reports failures, listing."""

from __future__ import annotations

import numpy as np
import pytest

from fraudkernel.detectors import BaseDetector, ScoreView, TrainView, get, list_detectors, register, unregister
from fraudkernel.detectors import registry as reg
from fraudkernel.schema import Requirements

BUILTIN = {"hand_rules", "gradient_boosting", "gradient_boosting_tuned", "gradient_boosting_raw", "isolation_forest"}


class _Const(BaseDetector):
    name = "const_test"
    paradigm = "rules"
    requires = Requirements(features=False)

    def fit(self, train: TrainView) -> _Const:
        return self

    def score(self, batch: ScoreView) -> np.ndarray:
        return np.zeros(len(batch.events))


def test_builtin_detectors_are_registered_with_paradigms():
    rows = {r["name"]: r for r in list_detectors()}
    assert BUILTIN <= set(rows)
    assert rows["hand_rules"]["paradigm"] == "rules" and rows["isolation_forest"]["paradigm"] == "anomaly"
    assert rows["gradient_boosting"]["paradigm"] == "tabular"
    assert rows["gradient_boosting"]["requires"]["features"] is True
    assert [r["name"] for r in list_detectors()] == sorted(rows)


def test_get_builds_a_detector_with_params():
    d = get("gradient_boosting", seed=7, n_estimators=11)
    assert isinstance(d, BaseDetector) and d.name == "gradient_boosting"
    assert d.get_params() == {"seed": 7, "n_estimators": 11}


def test_unknown_name_lists_the_known_ones():
    with pytest.raises(KeyError, match="hand_rules"):
        get("no_such_detector")


def test_register_a_class_and_unregister_it():
    register("const_test")(_Const)
    try:
        assert get("const_test").name == "const_test"
        assert any(r["name"] == "const_test" and r["requires"]["features"] is False for r in list_detectors())
        with pytest.raises(ValueError, match="already registered"):
            register("const_test")(_Const)
    finally:
        unregister("const_test")
    with pytest.raises(KeyError):
        get("const_test")


def test_a_factory_needs_explicit_metadata():
    with pytest.raises(ValueError, match="paradigm"):
        register("factory_test")(lambda: _Const())


class _FakeEP:
    def __init__(self, name, obj=None, exc=None):
        self.name, self.value, self._obj, self._exc = name, f"pkg:{name}", obj, exc

    def load(self):
        if self._exc:
            raise self._exc
        return self._obj


def test_entry_points_load_lazily_and_failures_are_reported(monkeypatch):
    monkeypatch.setattr(reg, "_EP_LOADED", False)
    monkeypatch.setattr(reg, "_EP_ERRORS", [])
    monkeypatch.setattr(reg, "_REGISTRY", dict(reg._REGISTRY))
    eps = [_FakeEP("third_party", _Const), _FakeEP("broken", exc=ImportError("missing dep"))]
    monkeypatch.setattr(reg.metadata, "entry_points", lambda group: eps)
    with pytest.warns(RuntimeWarning, match="broken"):
        d = get("third_party")
    assert isinstance(d, _Const)
    errs = reg.entry_point_errors()
    assert len(errs) == 1 and "broken" in errs[0] and "missing dep" in errs[0]
