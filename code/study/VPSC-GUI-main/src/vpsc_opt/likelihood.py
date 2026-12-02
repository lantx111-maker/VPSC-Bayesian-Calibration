"""Observation error is separate from numerical emulator error."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp


class GaussianObservation:
    def __init__(self, values, covariance):
        self.values = np.asarray(values, float)
        self.covariance = np.asarray(covariance, float)
        m = self.values.size
        if (self.values.ndim != 1 or self.covariance.shape != (m, m)
                or not np.all(np.isfinite(self.values)) or not np.all(np.isfinite(self.covariance))
                or not np.allclose(self.covariance, self.covariance.T)):
            raise ValueError("Finite vector and symmetric observation covariance required")
        try:
            self.factor = cho_factor(self.covariance, lower=True)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Observation covariance must be positive definite") from exc
        self.precision = cho_solve(self.factor, np.eye(m))
        self.normalisation = -.5*(m*np.log(2*np.pi)+2*np.log(np.diag(self.factor[0])).sum())

    def logpdf(self, prediction):
        residual = self.values-np.asarray(prediction, float)
        if residual.shape != self.values.shape or not np.all(np.isfinite(residual)):
            raise ValueError("Prediction must be finite and match observation shape")
        return float(self.normalisation-.5*residual@cho_solve(self.factor, residual))

    def gradient(self, prediction):
        return cho_solve(self.factor, self.values-np.asarray(prediction))


def mixture_loglike(observation, predictions, weights):
    predictions = np.asarray(predictions, float)
    w = np.asarray(weights, float)
    if (predictions.ndim != 2 or len(w) != len(predictions) or np.any(w < 0)
            or not np.all(np.isfinite(w)) or not np.isclose(w.sum(), 1)):
        raise ValueError("Texture weights must be nonnegative and sum to one")
    with np.errstate(divide='ignore'):
        terms = np.log(w)+[observation.logpdf(x) for x in predictions]
    value = logsumexp(terms)
    return float(value), np.exp(terms-value)


def history_covariance(strain, amplitude, correlation_length=.02, nugget_ratio=.25):
    strain = np.asarray(strain)
    if amplitude <= 0 or correlation_length <= 0 or nugget_ratio <= 0:
        raise ValueError("Positive observation noise controls required")
    return amplitude**2*(np.exp(-abs(strain[:,None]-strain[None,:])/correlation_length)
                         + nugget_ratio**2*np.eye(len(strain)))
