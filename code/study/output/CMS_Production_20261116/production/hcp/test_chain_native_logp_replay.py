"""Independent scalar-normal reconstruction with correlated observation errors."""
import numpy as np
from scipy.stats import multivariate_normal
from verify_hcp_chain_native_logp import gaussian_logp


def test_original_vector_likelihood_matches_independent_scipy_density():
    covariance = np.array([[2., .6, .1], [.6, 1., .2], [.1, .2, .7]])
    observation = np.array([2., -1., .5])
    response = np.array([[0., 0., 0.], [2., -1., .5], [3., 4., -2.]])
    expected = np.array([multivariate_normal.logpdf(observation, mean=y, cov=covariance) for y in response])
    np.testing.assert_allclose(gaussian_logp(response, observation, covariance), expected, rtol=0, atol=1e-13)
