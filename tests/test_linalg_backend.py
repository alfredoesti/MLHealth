"""Regression test for the scipy Cholesky defect found on macOS (logbook Session 27).

scipy 1.18.0/1.18.1 wheels built against Accelerate return, for `lower=True` and n >= 33,
a matrix whose upper triangle is not zeroed, so L @ L.T != A. sklearn's
GaussianProcessClassifier uses that factor in `latent_mean_and_variance`, the latent
variance becomes negative and PIKE-GP probabilities are NaN.
"""

import numpy as np
import pytest
import scipy.linalg as sl


@pytest.mark.parametrize("n", [16, 33, 80, 200])
@pytest.mark.parametrize("lower", [True, False])
def test_scipy_cholesky_returns_a_valid_triangular_factor(n, lower):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    spd = a @ a.T + n * np.eye(n)
    c = sl.cholesky(spd, lower=lower)
    tri = np.tril(c) if lower else np.triu(c)
    np.testing.assert_array_equal(c, tri)
    rebuilt = c @ c.T if lower else c.T @ c
    np.testing.assert_allclose(rebuilt, spd, rtol=0, atol=1e-9 * n)
