"""Recompute the fixed-slope FCC posterior from the archived native response grid."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.special import logsumexp

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY / "VPSC-GUI-main" / "src"))

from vpsc_opt.campaign import observation_covariance
from vpsc_opt.likelihood import GaussianObservation


def verify(directory):
    case = json.loads((directory / "analysis_case.json").read_text())
    calibration = [i for i, task in enumerate(case["tasks"]) if task["role"] == "calibration"]
    rng = np.random.default_rng(20261116)

    with np.load(directory / "native_library.npz") as library, np.load(
        directory / "reference_posteriors.npz"
    ) as reference:
        z = library["z"]
        theta = library["theta"]
        truth_row, = np.flatnonzero(np.all(theta == case["truth"], axis=1))
        responses = library["responses"][calibration]
        truth = responses[:, truth_row]
        covariance = [
            observation_covariance(case, history, case["tasks"][i])
            for i, history in zip(calibration, truth)
        ]
        observations = np.concatenate([
            history + rng.multivariate_normal(np.zeros(len(history)), cov)
            for history, cov in zip(truth, covariance)
        ])
        joint_covariance = block_diag(*covariance)
        observation_model = GaussianObservation(observations, joint_covariance)
        predictions = responses.transpose(1, 0, 2).reshape(len(z), -1)
        loglikes = np.array([observation_model.logpdf(row) for row in predictions])
        log_mass = loglikes + np.log(library["quadrature_weights"])
        weights = np.exp(log_mass - logsumexp(log_mass))

        np.testing.assert_array_equal(z, reference["z"])
        np.testing.assert_allclose(observations, reference["all_noisy_observation"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(joint_covariance, reference["all_noisy_covariance"])
        np.testing.assert_allclose(loglikes, reference["all_noisy_loglike"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(weights, reference["all_noisy_probability"], rtol=0, atol=1e-12)
        residual = theta - weights @ theta
        posterior_cov = residual.T @ (weights[:, None] * residual)
        correlation = posterior_cov[0, 1] / np.sqrt(posterior_cov[0, 0] * posterior_cov[1, 1])
        return {
            "grid_points": len(z),
            "fixed_slope_correlation": float(correlation),
            "max_posterior_mass_difference": float(np.max(abs(weights - reference["all_noisy_probability"]))),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_directory", type=Path, help="Directory containing the archived FCC grid and posterior")
    args = parser.parse_args()
    print(json.dumps(verify(args.benchmark_directory), indent=2))
