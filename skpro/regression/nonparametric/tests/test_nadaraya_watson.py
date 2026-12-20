"""Regression tests for the Nadaraya-Watson conditional density estimator."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.nonparametric import NadarayaWatsonCDE
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_pairwise_distances_large_offset():
    """Distances of large-offset features are not collapsed to zero.

    The expanded quadratic form lost all precision when the features had a
    large offset, so distinct points came out at distance 0.
    """
    A = np.array([[1e8 + 1]])
    B = np.array([[1e8], [1e8 + 1], [1e8 + 2]])

    dists = NadarayaWatsonCDE._pairwise_distances(A, B)

    np.testing.assert_allclose(dists, [[1.0, 0.0, 1.0]], atol=1e-6)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_predict_large_offset_features():
    """Predictions with large-offset features do not treat all points alike."""
    X = pd.DataFrame({"x": [1e8, 1e8 + 1, 1e8 + 2]})
    y = pd.DataFrame({"y": [0.0, 0.0, 100.0]})
    X_test = pd.DataFrame({"x": [1e8 + 1]})

    reg = NadarayaWatsonCDE(bandwidth=0.1, normalize_features=False).fit(X, y)
    prediction = reg.predict(X_test).iloc[0, 0]

    # the two neighbours at distance 1 get weight exp(-50), so the mean is
    # 100 * exp(-50) / (1 + 2 * exp(-50)) instead of (0 + 0 + 100) / 3
    expected = 100 * np.exp(-50) / (1 + 2 * np.exp(-50))
    assert prediction == pytest.approx(expected, rel=1e-6)
