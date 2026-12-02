"""Re-evaluate manuscript mechanism comparisons from compact native case outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def audit(production: Path) -> dict:
    bcc = production / "bcc"
    bcc_case = json.loads((bcc / "config.json").read_text())["case"]
    names = bcc_case["parameter_names"]
    pairs = [("tau0_MPa", "chi_debris"), ("chi_debris", "debris0")]
    correlations = {}
    for seed in (20261116, 20261117):
        with np.load(bcc / f"reference_{seed}/reference_population.npz") as records:
            coordinates = records["z"]
            weights = records["weights"]
        if not np.all(np.isfinite(coordinates)) or not np.isclose(weights.sum(), 1.0):
            raise ValueError(f"Expected normalised BCC weights for {seed}")
        mean = np.sum(weights[:, None] * coordinates, axis=0)
        centred = coordinates - mean
        covariance = np.sum(weights[:, None, None] * centred[:, :, None] * centred[:, None, :], axis=0)
        sd = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(sd, sd)
        correlations[str(seed)] = {
            f"{a} and {b}": float(correlation[names.index(a), names.index(b)])
            for a, b in pairs
        }

    with np.load(bcc / "generating_curves.npz") as arrays:
        densities = {
            path: arrays[f"{path}_density"][-1, 1:3].tolist()
            for path in ("tension_x", "shear_xy", "plane_strain")
        }

    source = production / "hcp/resolution/20261116/generating_only/native_responses.npz"
    with np.load(source) as arrays:
        reorientation = {
            path: {
                "PTR_at_0.05_0.10_0.15": row[-3:].tolist(),
                "T1_at_0.05_0.10_0.15": row[21:30:3].tolist(),
            }
            for path in ("tension_x", "compression_x", "tension_z", "shear_xy")
            for row in (arrays[f"generating__base64_60__{path}"],)
        }
    return {
        "BCC_reference_weighted_correlations": correlations,
        "BCC_final_nominal_step_forest_and_debris_per_m2": densities,
        "HCP_generating_reorientation_summaries": reorientation,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.production), indent=2))
