"""Compare HCP stress-only and full-observation fits using the original likelihood."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(hcp: Path) -> dict:
    result = {"basal_tau0_theta0_weighted_correlations": {}, "heldout_20261117": {}}
    inputs = set()
    for seed in (20261116, 20261117):
        correlations = {}
        for mode in ("stress_only", "full"):
            case_dir = hcp / mode / str(seed)
            case = case_dir / "case.json"
            population = case_dir / "reference/frozen/reference_population.npz"
            inputs.update([case, population])
            names = json.loads(case.read_text())["parameter_names"]
            columns = [names.index("basal_tau0"), names.index("basal_theta0")]
            with np.load(population) as arrays:
                coordinates = arrays["z"][:, columns]
                weights = arrays["weights"]
            np.testing.assert_allclose(weights.sum(), 1.0)
            centred = coordinates - np.sum(weights[:, None] * coordinates, axis=0)
            covariance = np.sum(
                weights[:, None, None] * centred[:, :, None] * centred[:, None, :], axis=0
            )
            correlations[mode] = float(covariance[0, 1] / np.sqrt(np.prod(covariance.diagonal())))
        result["basal_tau0_theta0_weighted_correlations"][str(seed)] = correlations

    traces = hcp / "resolution/20261116/generating_only/native_responses.npz"
    inputs.add(traces)
    with np.load(traces) as arrays:
        nominal = arrays["generating__base64_60__compression_z"][:21]
    for mode in ("stress_only", "full"):
        predictive = hcp / mode / "20261117/heldout_latent_predictive.npz"
        inputs.add(predictive)
        with np.load(predictive) as arrays:
            scale = arrays["display_scale"][:21]
            draws = arrays["full_native_draws"][:, :21] * scale
            mean = draws.mean(axis=0)
            interval = np.quantile(draws, [0.025, 0.975], axis=0)
            np.testing.assert_allclose(mean, arrays["mean"][:21])
            np.testing.assert_allclose(interval, arrays["quantiles"][[0, 2], :21])
        result["heldout_20261117"][mode] = {
            "n_draws": len(draws),
            "RMSE_MPa": float(np.sqrt(np.mean(np.square(mean - nominal * scale)))),
            "mean_pointwise_95pct_interval_width_MPa": float(np.mean(interval[1] - interval[0])),
        }
    result["input_sha256"] = {
        str(path.relative_to(hcp)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(inputs)
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hcp_production", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.hcp_production), indent=2, allow_nan=False))
