"""Reanalyse retained posterior-learning, derivative, and sampling records offline."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import csv
import json

import numpy as np

MATERIALS = ("fcc", "bcc", "hcp")
STRATEGIES = ("conditional", "density", "joint", "space_filling")
PACKED_COLUMNS = {
    "fcc": ("noise_seed", "KL_reference_to_surrogate",
            "native_posterior_centered_log_error_risk", "KL_reliable"),
    "bcc": ("noise_seed", "KL_native_to_GPmean",
            "native_posterior_centered_log_error_risk", "KL_reliable"),
    "hcp": ("observation_seed", "KL_native_to_GPmean",
            "native_centered_log_error_risk", "KL_forward_reliable"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def quantiles(values):
    return np.quantile(values, [0.25, 0.5, 0.75]).tolist()


def rank(values):
    ordered = np.argsort(values, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(values[ordered])) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values))
    for start, end in zip(starts, ends):
        ranks[ordered[start:end]] = (start + end - 1) / 2
    return ranks


def spearman(left, right):
    return float(np.corrcoef(rank(np.asarray(left)), rank(np.asarray(right)))[0, 1])


def audit_learning(production, material):
    noise, kl, risk, qualified = PACKED_COLUMNS[material]
    rows = read_csv(production / "production" / material / "learning_metrics.csv")
    final_budget = max(int(row["additional_histories"]) for row in rows)
    records = defaultdict(dict)
    excluded = 0
    for row in rows:
        key = (int(row[noise]), int(row["design_seed"]), int(row["additional_histories"]))
        if row[qualified] == "True" and row[kl] and row[risk]:
            assert row["strategy"] not in records[key]
            records[key][row["strategy"]] = (float(row[kl]), float(row[risk]))
        else:
            excluded += 1

    final = {key: values for key, values in records.items() if key[-1] == final_budget}
    assert len(final) == 10 and all(set(group) == set(STRATEGIES) for group in final.values())
    paired = {}
    for strategy in STRATEGIES[1:]:
        deltas = [values[strategy][0] - values["conditional"][0] for values in final.values()]
        paired[strategy] = {
            "q25_median_q75_alt_minus_conditional": quantiles(deltas),
            "conditional_lower": sum(delta > 0 for delta in deltas),
            "alternative_lower": sum(delta < 0 for delta in deltas),
            "differences": {f"{key[0]}/{key[1]}": delta for key, delta in zip(final, deltas)},
        }
    gains = {}
    for strategy in STRATEGIES:
        fractions = [1 - values[strategy][1] / records[(key[0], key[1], 0)][strategy][1]
                     for key, values in final.items()]
        gains[strategy] = quantiles(fractions)
    posterior_oriented_vs_lhs = {
        strategy: sum(values[strategy][0] < values["space_filling"][0] for values in final.values())
        for strategy in STRATEGIES[:-1]
    }

    # Compare strategies only within the same noise, pilot, and checkpoint.
    # Skip zero-budget ties and any checkpoint with an unqualified estimate.
    blocks = [list(values.values()) for key, values in records.items()
              if key[-1] and len(values) == len(STRATEGIES)
              and len(set(values.values())) > 1]
    correlations = [spearman(*np.asarray(block).T) for block in blocks]
    concordance = [np.sign(x[0] - y[0]) == np.sign(x[1] - y[1])
                   for block in blocks for x, y in combinations(block, 2)
                   if x[0] != y[0] and x[1] != y[1]]
    final_correlations = [spearman(*np.asarray(list(values.values())).T) for values in final.values()]
    best_matches = sum(min(values, key=lambda key: values[key][0]) ==
                       min(values, key=lambda key: values[key][1]) for values in final.values())
    stderr_col = kl + "_MCSE"
    final_rows = [row for row in rows if int(row["additional_histories"]) == final_budget]
    errors = [float(row[stderr_col]) for row in final_rows]
    return {
        "final_kl_by_strategy_q25_median_q75": {
            strategy: quantiles([values[strategy][0] for values in final.values()])
            for strategy in STRATEGIES},
        "paired_kl": paired, "final_risk_reduction_fraction_q25_median_q75": gains,
        "final_strict_wins_vs_lhs": posterior_oriented_vs_lhs,
        "forward_kl_final_MCSE_min_median_max": np.quantile(errors, [0, 0.5, 1]).tolist(),
        "unavailable_or_unqualified_rows": excluded,
        "qualified_matched_nonpilot_blocks": len(blocks),
        "blockwise_kl_risk_spearman_q25_median_q75": quantiles(correlations),
        "blockwise_kl_risk_pairwise_concordance": float(np.mean(concordance)),
        "final_blockwise_kl_risk_spearman_q25_median_q75": quantiles(final_correlations),
        "final_lowest_risk_matches_lowest_kl": best_matches,
    }


def rank_comparison(left, right):
    # Stable candidate index resolves any exact score ties at the top-10 cutoff.
    top10_left = set(np.argsort(-left, kind="stable")[:10])
    top10_right = set(np.argsort(-right, kind="stable")[:10])
    return {"spearman": spearman(left, right), "top10_overlap": len(top10_left & top10_right)}


def audit_ranking(production, material, metadata):
    folder = production / "verification/quadrature_sensitivity"
    with np.load(folder / f"{material}_fixed_candidate_scores.npz") as scores:
        original = scores["original_scores"]
        small = [scores[f"IS32_repeat{i}_scores"] for i in range(10)]
        large = [scores[f"IS128_repeat{i}_scores"] for i in range(3)]
    consensus = np.median(large, axis=0)
    stable = [rank_comparison(draw, consensus) for draw in small]
    individual = [rank_comparison(original, draw) for draw in large]
    old = int(np.argmax(original))
    return {
        "candidate_count": len(original),
        "local32_vs_median_IS128": rank_comparison(original, consensus),
        "individual_IS128_vs_local32": individual,
        "IS32_replicates_vs_median_IS128": stable,
        "selected_candidate_IS128_ranks": [int(np.where(np.argsort(-draw, kind="stable") == old)[0][0] + 1)
                                           for draw in large],
        "original_choice_over_best_IS128": [float(draw[old] / max(draw)) for draw in large],
        "IS128_maximum_projector_difference": max(
            (value["projector_Frobenius_difference"], group)
            for item in metadata["resamples"] if item["states"] == 128
            for group, value in item["weak_information_changes"].items()
        ),
    }


def audit_derivatives(production):
    base = production / "production/hcp"
    columns = read_csv(base / "GP_native_jacobian_columns.csv")
    matrices = read_csv(base / "GP_native_conditional_information.csv")
    families = {}
    for group in sorted({row["family"] for row in matrices}):
        grouped = defaultdict(list)
        for row in columns:
            if row["parameter"].startswith(group + "_"):
                grouped[(row["noise_seed"], row["data_fit_state"])].append(row)
        assert len(grouped) == 4 and {len(rows) for rows in grouped.values()} == {3}
        group_errors = [
            np.linalg.norm([float(row["error_column_L2"]) for row in rows]) /
            np.linalg.norm([float(row["native_column_L2"]) for row in rows])
            for rows in grouped.values()
        ]
        information = [row for row in matrices if row["family"] == group]
        families[group] = {
            "jacobian_block_relative_Frobenius_min_max": [min(group_errors), max(group_errors)],
            "conditional_information_relative_Frobenius_min_max": np.quantile(
                [float(row["relative_conditional_information_Frobenius_error"]) for row in information],
                [0, 1]).tolist(),
            "maximum_weak_principal_angle_deg": max(float(row["weak_subspace_principal_angle_max_deg"])
                                                    for row in information),
        }
    return families


def audit_selected_score_terms(production, material):
    base = production / "production"
    mechanism_shares = []
    explored = 0
    maximum_score_error = 0.0
    for noise in (20261116, 20261117):
        for design in (17, 29, 43, 61, 89):
            relative = {
                "fcc": f"fcc/noise_{noise}/design_{design}/conditional",
                "bcc": f"bcc/designs_{noise}/seed{design}_conditional",
                "hcp": f"hcp/full/{noise}/training/conditional_{design}",
            }[material]
            for row in read_json(base / relative / "acquisition.json"):
                if row["exploration"]:
                    explored += 1
                    continue
                risk = row["delta_risk"] / max(row["risk"], 1e-12)
                mechanism = row["delta_moment"] / max(row["moment_risk"], 1e-12)
                assert min(risk, mechanism) >= 0 and risk + mechanism > 0
                reconstructed = (risk + mechanism) / row["estimated_cost"]
                maximum_score_error = max(maximum_score_error, abs(reconstructed - row["score"]))
                mechanism_shares.append(mechanism / (risk + mechanism))
    assert maximum_score_error < 1e-9
    return {
        "exploration_queries": explored,
        "scored_queries": len(mechanism_shares),
        "mechanism_share_q25_median_q75": quantiles(mechanism_shares),
        "mechanism_term_larger": sum(share > 0.5 for share in mechanism_shares),
        "max_reconstructed_score_abs_error": maximum_score_error,
        "scope": "Selected conditional histories only, excluding forced exploration. Relative term size is not a counterfactual choice test.",
    }


def audit_sampling(base, method):
    report = read_json(base / "sampling_summary.json")
    steps = report["steps_per_chain"]
    proposals = 4 * steps
    accept = report["acceptance"]
    stage1 = report["stage1_acceptance"]
    calls = report["exact_calls"]
    diagnostics = report["diagnostics"]
    cost = report["cost"]
    assert cost["native_histories"] + cost["cached_histories"] == cost["history_requests"]
    assert np.isclose(calls / proposals, stage1, atol=4 / proposals)
    qualified = diagnostics["rhat_max"] < 1.01 and diagnostics["ess_min"] >= 400
    assert qualified == diagnostics["converged"]
    return {
        "steps_per_chain": steps, "burn_per_chain": report["burn_per_chain"],
        "full_acceptance": accept, "da_stage1_pass_fraction": stage1 if method == "da" else None,
        "da_stage2_acceptance_given_pass": accept / stage1 if method == "da" else None,
        "native_likelihood_calls": calls, "native_likelihood_calls_per_proposal": calls / proposals,
        "executed_native_histories": cost["native_histories"], "cached_histories": cost["cached_histories"],
        "native_cpu_seconds": cost["native_cost_seconds_actual"],
        "current_sampling_python_cpu_seconds": report["python_cpu_seconds"],
        "native_cpu_seconds_per_min_ess": (cost["native_cost_seconds_actual"] / diagnostics["ess_min"]
                                          if qualified else None),
        "rhat_max": diagnostics["rhat_max"], "minimum_ess": diagnostics["ess_min"],
        "qualified": qualified,
    }


def weighted_summary(z, weights):
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(weights)):
        raise ValueError("Reference states and weights must be finite")
    weights = weights / np.sum(weights)
    mean = np.sum(weights[:, None] * z, axis=0)
    standard_deviation = np.sqrt(np.sum(weights[:, None] * np.square(z - mean), axis=0))
    quantiles_by_coordinate = []
    for values in z.T:
        order = np.argsort(values)
        quantiles_by_coordinate.append(np.interp(
            [0.025, 0.5, 0.975], np.cumsum(weights[order]), values[order]))
    return mean, standard_deviation, np.array(quantiles_by_coordinate)


def audit_reference(base):
    report = read_json(base / "reference_summary.json")
    with np.load(base / "reference_population.npz") as population:
        z, weights = population["z"], population["weights"]
    batches = sorted(base.glob("batch*.npz"))
    offset = 0
    for batch in batches:
        with np.load(batch) as archive:
            states = archive["z"]
        assert np.array_equal(states, z[offset:offset + len(states)])
        offset += len(states)
    assert offset == len(z)
    sd = weighted_summary(z, weights)[1]
    half = len(z) // 2
    first = weighted_summary(z[:half], weights[:half])
    second = weighted_summary(z[half:], weights[half:])
    return {
        "draws": len(z), "batches": len(batches), "weighted_ess": report["ess"],
        "maximum_normalized_weight": float(np.max(weights / sum(weights))),
        "between_halves_max_mean_SD": float(np.max(np.abs(first[0] - second[0]) / sd)),
        "between_halves_max_q025_q50_q975_SD": np.max(np.abs(first[2] - second[2]) / sd[:, None],
                                                   axis=0).tolist(),
    }


def audit_prediction_split(archive_path, index_key, draws_key, cutoff):
    """Compare predictions drawn from the two independently generated batch groups."""
    with np.load(archive_path) as archive:
        batch_group = archive[index_key] < cutoff
        stress = 20.0 * archive[draws_key][:, :21]
    stress_a, stress_b = stress[batch_group], stress[~batch_group]
    bounds_a = np.quantile(stress_a, [0.025, 0.975], axis=0)
    bounds_b = np.quantile(stress_b, [0.025, 0.975], axis=0)
    return {
        "retained_draws_per_reference_batch_group": [len(stress_a), len(stress_b)],
        "maximum_pooled_conditional_mean_mcse_MPa": float(np.max(stress.std(axis=0) / np.sqrt(len(stress)))),
        "maximum_between_group_mean_difference_MPa": float(np.max(np.abs(stress_a.mean(axis=0) -
                                                                        stress_b.mean(axis=0)))),
        "maximum_between_group_endpoint_difference_MPa": float(np.max(np.abs(bounds_a - bounds_b))),
        "scope": "Retained resamples assigned to the two source-batch groups. Differences combine reference and conditional resampling variation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_output", type=Path, help="Full numerical archive: study/output")
    parser.add_argument("output", type=Path, help="Report file")
    args = parser.parse_args()
    production = args.study_output / "CMS_Production_20261116"
    supplement = args.study_output / "CMS_HCP_Supplement_20261120"
    output = args.output
    audit_path = production / "verification/quadrature_sensitivity/audit.json"
    metadata = read_json(audit_path)["cases"]
    hcp = production / "production/hcp/full"
    startup = read_json(hcp.parent / "startup_cost_union_development.json")
    mismatch = supplement / "kappa20_is/reference_v4"
    assert startup["passed"] and startup["native_calls"] == 0
    main_results = {
        "learning": {m: audit_learning(production, m) for m in MATERIALS},
        "selected_score_terms": {m: audit_selected_score_terms(production, m) for m in MATERIALS},
        "quadrature": {m: audit_ranking(production, m, metadata[m]) for m in MATERIALS},
        "hcp_derivative_blocks": audit_derivatives(production),
        "hcp_sampling": {
            key: {mode: audit_sampling(paths[mode], mode) for mode in ("da", "mh")}
            for key, paths in [
                ("noise1", {m: hcp / f"20261116/sampling/conditional_17_{m}_marginal" for m in ("da", "mh")}),
                ("noise2_original_checkpoint", {
                    m: hcp / f"20261117/disk_recovery_20261120/conditional_17_{m}_marginal" for m in ("da", "mh")}),
                ("noise2_sealed_extension", {
                    m: supplement / f"noise_20261117/sealed_{m}" for m in ("da", "mh")}),
            ]
        },
        "hcp_nominal_reference": {
            str(noise): audit_reference(hcp / str(noise) / "reference/frozen")
            for noise in (20261116, 20261117)},
        "hcp_shared_startup_native_cpu_seconds": {
            noise: report["native_CPU_seconds_deduplicated"]
            for noise, report in startup["reports"].items()
            if report["all_native_CPU_measured"]
        },
        "hcp_heldout_stress_reference_group_splits": {
            "noise1": audit_prediction_split(hcp / "20261116/heldout_latent_predictive.npz",
                                             "reference_indices", "full_native_draws", 16 * 1024),
            "noise2": audit_prediction_split(hcp / "20261117/heldout_latent_predictive.npz",
                                             "reference_indices", "full_native_draws", 28 * 1024),
            "texture_mismatch": audit_prediction_split(mismatch / "heldout_predictive_vectors.npz",
                                                        "indices", "native_vectors", 3 * 384),
        },
    }
    output.write_text(json.dumps(main_results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
