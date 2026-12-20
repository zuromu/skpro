"""Tests for quantile-parameterized distributions."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.qpd import QPD_B, QPD_S, QPD_U
from skpro.distributions.qpd_empirical import QPD_Empirical
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(QPD_B),
    reason="run test only if softdeps are present and incrementally (if requested)",  #
)
def test_qpd_b_simple_use():
    """Test simple use of qpd with bounded mode."""
    qpd = QPD_B(
        alpha=0.2,
        qv_low=[1, 2],
        qv_median=[3, 4],
        qv_high=[5, 6],
        lower=0,
        upper=10,
    )

    qpd.mean()


@pytest.mark.skipif(
    not run_test_for_class(QPD_B),
    reason="run test only if softdeps are present and incrementally (if requested)",  #
)
def test_qpd_b_pdf():
    """Test pdf of qpd with bounded mode."""
    # these parameters should produce a uniform on -0.5, 0.5
    qpd_linear = QPD_B(
        alpha=0.2,
        qv_low=-0.3,
        qv_median=0,
        qv_high=0.3,
        lower=-0.5,
        upper=0.5,
    )
    x = np.linspace(-0.45, 0.45, 100)
    pdf_vals = [qpd_linear.pdf(x_) for x_ in x]
    np.testing.assert_allclose(pdf_vals, 1.0, rtol=1e-5)


@pytest.mark.skipif(
    not run_test_for_class(QPD_S),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_qpd_s_simple_use():
    """Test simple use of qpd with semi-bounded mode."""
    qpd = QPD_S(
        alpha=0.2,
        qv_low=[1, 2],
        qv_median=[3, 4],
        qv_high=[5, 6],
        lower=0,
    )

    qpd.mean()


@pytest.mark.skipif(
    not run_test_for_class(QPD_U),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_qpd_u_simple_use():
    """Test simple use of qpd with un-bounded mode."""
    qpd = QPD_U(
        alpha=0.2,
        qv_low=[1, 2],
        qv_median=[3, 4],
        qv_high=[5, 6],
    )

    qpd.mean()


@pytest.mark.skipif(
    not run_test_for_class(QPD_Empirical),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_qpd_empirical_weights_per_instance():
    """Test that weights use each instance's own quantile levels."""
    idx = pd.MultiIndex.from_tuples(
        [(0.2, 0), (0.5, 0), (0.6, 0), (0.5, 1), (0.9, 1)],
        names=["alpha", "sample"],
    )
    quantiles = pd.DataFrame({"a": [0.0, 10.0, 20.0, 0.0, 10.0]}, index=idx)

    both = QPD_Empirical(quantiles, index=pd.RangeIndex(2), columns=pd.Index(["a"]))
    only0 = QPD_Empirical(
        quantiles.loc[(slice(None), 0), :],
        index=pd.RangeIndex(1),
        columns=pd.Index(["a"]),
    )

    # instance 0 has levels 0.2, 0.5, 0.6, so its weights are 0.35, 0.2, 0.45
    np.testing.assert_allclose(both.mean().values.ravel()[0], 11.0)
    np.testing.assert_allclose(only0.mean().values.ravel()[0], 11.0)
