"""Tests for the Nadaraya-Watson conditional density estimator."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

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
    """Distances stay exact for features with a large offset.

    The expanded quadratic form ``|a|^2 - 2 a.b + |b|^2`` cancels to zero
    when the points differ by much less than their offset.
    """
    A = np.array([[1e8 + 1], [1e8 + 2]])
    B = np.array([[1e8], [1e8 + 1], [1e8 + 2]])
    expected = np.array([[1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])

    dists = NadarayaWatsonCDE._pairwise_distances(A, B)

    np.testing.assert_allclose(dists, expected)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_predict_large_offset():
    """Predictions do not collapse to an unweighted mean for large offsets."""
    X = pd.DataFrame({"x": [1e8, 1e8 + 1, 1e8 + 2]})
    y = pd.DataFrame({"y": [0.0, 0.0, 100.0]})
    X_test = pd.DataFrame({"x": [1e8 + 1]})
    model = NadarayaWatsonCDE(bandwidth=0.1, normalize_features=False).fit(X, y)

    prediction = model.predict(X_test).iloc[0, 0]

    # the nearest neighbour dominates, the unweighted mean would be 33.3
    assert prediction < 1e-10
