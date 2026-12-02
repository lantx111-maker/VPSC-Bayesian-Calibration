"""Replay the Fig. 5(c) BCC pair and Fig. 3 FCC quadrature from archived arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PATHS = ("tension_x", "shear_xy")
SEEDS = (20261116, 20261117)
QUANTILES = (0.025, 0.5, 0.95, 0.975)


class Archive:
    def __init__(self, root):
        self.root = root
        self.sha256 = {}

    def read(self, relative_path):
        source = self.root / relative_path
        self.sha256[str(relative_path)] = hashlib.sha256(source.read_bytes()).hexdigest()
        if source.suffix == ".json":
            return json.loads(source.read_text(encoding="utf-8"))
        with np.load(source, allow_pickle=False) as values:
            return dict(values)


def log_likelihood(stress, observed, covariance):
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, (stress - observed).T)
    normalizer = -0.5 * len(observed) * np.log(2 * np.pi) - np.log(chol.diagonal()).sum()
    return normalizer - 0.5 * np.sum(whitened**2, axis=0)


def normalized_mass(log_mass):
    mass = np.exp(log_mass - log_mass.max())
    return mass / mass.sum()


def weighted_quantiles(values, weights):
    order = np.argsort(values, kind="stable")
    ordered = weights[order] / weights.sum()
    return np.interp(QUANTILES, np.cumsum(ordered) - ordered / 2, values[order]).tolist()


def weighted_correlation(values, weights):
    weights = weights / weights.sum()
    centered = values[:, :2] - weights @ values[:, :2]
    covariance = centered.T @ (weights[:, None] * centered)
    return float(covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1]))


def matched_pairs(candidates, stress, forest):
    left, right = [], []
    # Ascending source order provides the documented pair tie break.
    for offset, row in enumerate(candidates):
        others = candidates[offset + 1:]
        near = others[np.max(np.abs(stress[others] - stress[row]), axis=1) <= 1.0]
        left.extend([row] * len(near))
        right.extend(near)
    left, right = np.asarray(left), np.asarray(right)
    return left, right, np.abs(forest[left] - forest[right])


def audit_bcc(archive):
    root = Path("production/bcc")
    case = archive.read(root / "config.json")["case"]
    bounds = np.asarray([case["lower"], case["upper"]])
    summaries = {}
    for seed in SEEDS:
        reference = archive.read(root / f"reference_{seed}/reference_population.npz")
        z, logp, logq, weights = (reference[key] for key in ("z", "logp", "logq", "weights"))
        valid = np.flatnonzero(weights > 0)
        np.testing.assert_allclose(normalized_mass(logp - logq), weights, rtol=5e-13, atol=0)
        history = {}
        for path in PATHS:
            source = archive.read(root / f"prediction_{seed}/native_reference_{path}_mechanism_density.npz")
            np.testing.assert_array_equal(source["z"], z)
            np.testing.assert_array_equal(source["weights"], weights)
            np.testing.assert_array_equal(source["grid"], np.linspace(case["strain_min"], 0.15, 21))
            assert np.all(np.isfinite(source["stress_MPa"][valid]))
            assert np.all(source["density"][valid, -1, :2] > 0)
            history[path] = source

        holdout = archive.read(root / f"prediction_{seed}/reference_native_prediction.npz")
        np.testing.assert_array_equal(holdout["z"], z)
        np.testing.assert_array_equal(holdout["weights"], weights)
        assert np.all(holdout["valid"][valid]) and "density" not in holdout

        observation = archive.read(root / f"observation_{seed}/observations.npz")
        manifest = archive.read(root / f"observation_{seed}/observation_manifest.json")
        assert manifest["slices"] == {"tension_x": [0, 21], "shear_xy": [21, 42]}
        stress = np.concatenate([history[path]["stress_MPa"] for path in PATHS], axis=1)
        ll = log_likelihood(stress[valid] / case["tau_ref_MPa"], observation["values"], observation["covariance"])
        np.testing.assert_allclose(ll, logp[valid], rtol=0, atol=5e-11)

        terminal = {}
        for path in PATHS:
            terminal[path] = {
                name: weighted_quantiles(history[path]["density"][valid, -1, column] / 1e12, weights[valid])
                for column, name in enumerate(("forest", "debris"))
            }
        summaries[str(seed)] = {
            "proposal_rows": len(z), "positive_weight_rows": len(valid),
            "effective_reference_size": float(1 / (weights @ weights)),
            "max_log_likelihood_replay_error": float(np.max(np.abs(ll - logp[valid]))),
            "terminal_density_quantiles_1e12_per_m2": terminal,
        }

        if seed != SEEDS[0]:
            continue
        ordered = valid[np.argsort(-logp[valid], kind="stable")]
        cutoff = np.searchsorted(np.cumsum(weights[ordered]), 0.95 * weights.sum()) + 1
        candidates = np.sort(ordered[:cutoff])
        left, right, gaps = matched_pairs(candidates, stress, history["tension_x"]["density"][:, -1, 0])
        best = gaps.argmax()
        selected = np.array([left[best], right[best]])
        np.testing.assert_array_equal(selected, [735, 2369])
        assert len(candidates) == 2369 and len(gaps) == 3928
        theta = bounds[0] + z[selected] * (bounds[1] - bounds[0])
        lattice = case["parameter_names"].index("tau0_MPa")
        selected_paths = {}
        for path in PATHS:
            state = history[path]
            stress_gap = state["stress_MPa"][selected[1]] - state["stress_MPa"][selected[0]]
            selected_paths[path] = {
                "strain": state["grid"].tolist(),
                "signed_stress_B_minus_A_MPa": stress_gap.tolist(),
                "max_absolute_stress_gap_MPa": float(np.max(np.abs(stress_gap))),
                "rms_stress_gap_MPa": float(np.sqrt(np.mean(stress_gap**2))),
                "terminal_forest_debris_per_m2_by_state": state["density"][selected, -1, :2].tolist(),
            }
        selected_pair = {
            "zero_based_rows": selected.tolist(),
            "physical_parameter_order": case["parameter_names"],
            "physical_parameters": theta.tolist(),
            "log_likelihood": logp[selected].tolist(),
            "log_proposal_density_in_unit_coordinates": logq[selected].tolist(),
            "normalized_importance_weights": weights[selected].tolist(),
            "likelihood_ratio_B_over_A": float(np.exp(logp[selected[1]] - logp[selected[0]])),
            "lattice_resistance_gap_A_minus_B_MPa": float(theta[0, lattice] - theta[1, lattice]),
            "paths": selected_paths,
            "terminal_Tx_forest_gap_1e12_per_m2": float(gaps[best] / 1e12),
            "candidate_rows": len(candidates),
            "candidate_weight": float(weights[candidates].sum()),
            "eligible_distinct_unordered_pairs": len(gaps),
            "matched_Tx_forest_gap_quantiles_1e12_per_m2": weighted_quantiles(gaps / 1e12, weights[left] * weights[right]),
        }

    return {
        "quantile_probabilities": QUANTILES,
        "quantile_rule": "Linear interpolation at midpoint cumulative weight positions",
        "pair_gap_reference": "Products of row weights, conditional on two different retained rows passing both 1 MPa path criteria",
        "log_likelihood_convention": "Normalized Gaussian likelihood of 42 stress samples divided by tau_ref=20 MPa; the admissible unit-coordinate log prior is set to zero",
        "terminal_strain": 0.15,
        "density_availability": "Aligned positive-weight rows have forest and debris density histories for Tx and Sxy. The aligned plane-strain prediction array saves only stress.",
        "grain_crss_availability": "Native law 20 (UPDATE_CRSS_DD in vpsc8sub.for) writes grain-weighted phase aggregates in DIS_DEN.OUT, with per-grain CRSS diagnostics disabled. The lattice term equals tau0 with the archived configuration. A grain-average of nonlinear forest and debris CRSS contributions cannot be recovered from these density averages.",
        "realizations": summaries,
        "selected_pair": selected_pair,
    }


def audit_fcc(archive):
    fixed = Path("manuscript/benchmarks/fcc")
    free = Path("production/fcc/noise_20261116")
    base = archive.read(fixed / "reference_posteriors.npz")
    base_library = archive.read(fixed / "native_library.npz")
    refined = archive.read(fixed / "local_refinement_posteriors.npz")
    refined_library = archive.read(fixed / "local_refinement_library.npz")
    fixed_case = archive.read(fixed / "analysis_case.json")
    free_case = archive.read(free / "case.json")
    observation = archive.read(free / "observations.npz")
    free_reference = archive.read(free / "continuous_reference/reference_population.npz")
    np.testing.assert_array_equal(base["all_noisy_observation"], observation["values"])
    np.testing.assert_array_equal(base["all_noisy_covariance"], observation["covariance"])
    assert fixed_case["tasks"] == free_case["tasks"]
    assert fixed_case["full_parameters"] == free_case["full_parameters"]
    assert fixed_case["parameter_names"] == free_case["parameter_names"][:2] == ["tau0", "tau1"]
    for side in ("lower", "upper"):
        assert fixed_case[side] == free_case[side][:2]
    assert fixed_case["tau_ref_MPa"] == free_case["tau_ref_MPa"] == 20
    assert len(base["z"]) == 25**2 and len(refined["z"]) == 39 * 41
    errors, correlations = {}, {}
    for name, posterior, library, key in (
        ("base_25x25", base, base_library, "all_noisy"),
        ("locally_refined_39x41", refined, refined_library, "noise_0.16"),
    ):
        np.testing.assert_array_equal(posterior["z"], library["z"])
        np.testing.assert_array_equal(posterior["quadrature_weights"], library["quadrature_weights"])
        stress = np.concatenate(library["responses"][:2], axis=1)
        loglike = log_likelihood(stress, observation["values"], observation["covariance"])
        np.testing.assert_allclose(loglike, posterior[key + "_loglike"], rtol=0, atol=5e-11)
        mass = normalized_mass(loglike + np.log(posterior["quadrature_weights"]))
        np.testing.assert_allclose(mass, posterior[key + "_probability"], rtol=1e-10, atol=1e-15)
        errors[name] = float(np.max(np.abs(loglike - posterior[key + "_loglike"])))
        correlations[name] = weighted_correlation(posterior["z"], mass)

    delta = correlations["locally_refined_39x41"] - correlations["base_25x25"]
    return {
        "observations_and_covariance_bitwise_equal_fixed_and_free": True,
        "fixed_theta0_MPa": fixed_case["full_parameters"]["fcc"][2] * fixed_case["tau_ref_MPa"],
        "stress_error_amplitude_MPa": fixed_case["stress_noise"] * fixed_case["tau_ref_MPa"],
        "fixed_theta0_tau0_tau1_correlations": correlations,
        "fixed_theta0_change_refined_minus_base": delta,
        "fixed_theta0_max_log_likelihood_replay_errors": errors,
        "continuous_free_theta0_tau0_tau1_correlation": weighted_correlation(free_reference["z"], free_reference["weights"]),
        "scope": "Refined fixed-slope quadrature uses the archived nonuniform 39 by 41 tensor grid of retained coarse nodes and additional native nodes. Panel (b) uses separate continuous importance integration.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production_root", type=Path, help="CMS_Production_20261116 directory")
    parser.add_argument("output", type=Path, help="Destination for the JSON audit receipt")
    arguments = parser.parse_args()
    archive = Archive(arguments.production_root)
    report = {"native_solver_calls": 0, "bcc": audit_bcc(archive), "fcc": audit_fcc(archive), "inputs_sha256": archive.sha256}
    arguments.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
