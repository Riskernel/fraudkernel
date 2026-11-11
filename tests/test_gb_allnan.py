"""GradientBoosting must tolerate feature columns that are all-NaN in the training rows."""

import numpy as np
import pandas as pd

from fraudkernel.baselines import GradientBoosting


def test_all_nan_column_fits_and_scores():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=500), "dead": np.nan, "b": rng.normal(size=500)})
    y = (X["a"] + rng.normal(scale=0.3, size=500) > 0).astype(int)
    model = GradientBoosting(n_estimators=20).fit(X, y)
    score = model.score(X)
    assert score.shape == (500,) and np.isfinite(score).all()
    assert score[y.to_numpy() == 1].mean() > score[y.to_numpy() == 0].mean()
