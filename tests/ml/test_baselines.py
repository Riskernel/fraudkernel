import numpy as np
import pytest
from toy import toy_world

from fraudkernel.baselines import GradientBoosting, HandRules, IsolationForestBaseline, default_baselines
from fraudkernel.eval import auc
from fraudkernel.features import build_features


@pytest.fixture(scope="module")
def world():
    df = toy_world()
    return df, build_features(df)


@pytest.mark.parametrize("cls", default_baselines())
def test_interface_and_determinism(world, cls):
    df, X = world
    y = df["is_fraud"].to_numpy().astype(int)
    a = cls().fit(X, y).score(X)
    b = cls().fit(X, y).score(X)
    assert a.shape == (len(X),) and np.isfinite(a).all()
    assert np.array_equal(a, b)
    assert auc(y, a) > 0.5  # every baseline beats chance on the toy world


def test_gradient_boosting_single_class_and_unfitted(world):
    _, X = world
    g = GradientBoosting().fit(X, np.zeros(len(X), dtype=int))
    assert (g.score(X) == 0).all()
    with pytest.raises(RuntimeError):
        GradientBoosting().score(X)
    with pytest.raises(RuntimeError):
        IsolationForestBaseline().score(X)


def test_rules_fire_on_velocity_and_are_label_free(world):
    df, X = world
    s = HandRules().fit(X).score(X)
    burst = (df["typology"] == "card_testing").to_numpy()
    assert s[burst].mean() > s[~burst].mean()
    assert HandRules().score(X.iloc[:0]).shape == (0,)
