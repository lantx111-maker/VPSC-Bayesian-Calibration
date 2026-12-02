"""Recompute paired KL contrasts, HCP costs and predictive checks from the numerical archive."""
from collections import defaultdict
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

sys.dont_write_bytecode = True

NOISES = (20261116, 20261117)
STRATEGIES = ("conditional", "density", "joint", "space_filling")
MATERIALS = ("fcc", "bcc", "hcp")
BOOTSTRAP_REPEATS = 8000
SEED = 202611212


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weighted_interval(x, weights, probabilities=(0.025, 0.975)):
    order = np.argsort(x)
    return np.interp(probabilities, (np.cumsum(weights[order]) - 0.5 * weights[order]) / weights.sum(), x[order])


def batch_contrasts(hcp):
    """Bootstrap native batches jointly and GP batches by their reused seed."""
    sys.path.insert(0, str(hcp))
    from offline_gp_metrics import saved_gp_mean_log_density

    metadata = read(hcp / "gp_snapshot.json")
    model = hcp / metadata["path"]
    assert digest(model) == metadata["sha256"]
    spec = importlib.util.spec_from_file_location("frozen_hcp_gp", model)
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)
    tasks = [entry["name"] for entry in read(hcp / "config.json")["case"]["tasks"]
             if entry["role"] == "calibration"]
    learning = rows(hcp / "learning_metrics.csv")
    epoch = max(int(row["additional_histories"]) for row in learning)
    final = [row for row in learning if int(row["additional_histories"]) == epoch]
    assert len(final) == 40
    rng = np.random.default_rng(SEED)
    all_pairs = defaultdict(list)
    for noise in NOISES:
        ref = hcp / f"full/{noise}/reference/frozen"
        native = read(ref / "reference_summary.json")
        with np.load(ref / "reference_population.npz") as archive:
            z, weights, native_logp = (archive[key] for key in ("z", "weights", "logp"))
        total_batches = len(list(ref.glob("batch_*.npz")))
        assert total_batches * 1024 == len(z)
        # Within a realisation the same native resample serves all five designs and strategies.
        native_bootstrap = rng.multinomial(total_batches, np.full(total_batches, 1 / total_batches),
                                           size=BOOTSTRAP_REPEATS)
        native_mass = weights.reshape(total_batches, 1024).sum(axis=1)
        bootstrap_mass = native_bootstrap @ native_mass
        with np.load(hcp / f"observations_{noise}.npz") as obs:
            observed, covariance = obs["values"], obs["covariance"]
        for design in (17, 29, 43, 61, 89):
            paired = {}
            for strategy in STRATEGIES:
                row = next(row for row in final if (row["observation_seed"], row["design_seed"], row["strategy"])
                           == (str(noise), str(design), strategy))
                assert row["KL_forward_reliable"] == "True"
                assert row["GP_normalizer_kind"] == "independent-GP-only-proposal"
                location = hcp / f"full/{noise}/training/{strategy}_{design}"
                gp_ref = location / f"query_{epoch:02d}_GP_reference"
                summary = read(gp_ref / "gp_reference_summary.json")
                adaptation = read(gp_ref / "gp_adaptation.json")
                if "seed" in adaptation:
                    gp_seed = adaptation["seed"] + 9 * 104729
                    batch_log_z = np.array([batch["logZ"] for batch in summary["batches"]])
                else:
                    assert adaptation["new_final_draws_independent"]
                    gp_seed = noise + design * 100 + epoch * 10007 + 500001
                    # Recover each equal-size batch's mass from saved cumulative means.
                    cumulative = np.array([batch["cumulative_logZ"] for batch in summary["batches"]])
                    anchor = cumulative.max()
                    totals = np.exp(cumulative - anchor) * np.arange(1, len(cumulative) + 1)
                    batch_log_z = anchor + np.log(np.diff(totals, prepend=0.0))
                assert [batch["batch"] for batch in summary["batches"]] == list(range(1, len(summary["batches"]) + 1))
                assert {batch["n"] for batch in summary["batches"]} == {4096}
                np.testing.assert_allclose(logsumexp(batch_log_z) - np.log(len(batch_log_z)), summary["logZ"], rtol=0, atol=1e-11)
                approximate = saved_gp_mean_log_density(location, epoch, tasks, z, observed, covariance, gp.BlockGP)
                finite = np.isfinite(native_logp) & np.isfinite(approximate)
                assert np.all(finite[weights > 0])
                delta = np.zeros(len(z))
                delta[finite] = native_logp[finite] - approximate[finite]
                forward_kl = weights @ delta + summary["logZ"] - native["logZ"]
                np.testing.assert_allclose(forward_kl, float(row["KL_native_to_GPmean"]), rtol=0, atol=3e-9)
                native_num = (weights * delta).reshape(total_batches, 1024).sum(axis=1)
                paired[strategy] = (forward_kl, native_num, batch_log_z, gp_seed)

            # GP adaptation used different proposals but reused the same batch seeds.
            # A shared Poisson multiplicity for each aligned GP batch index retains
            # this pairing even where strategy-specific stopping led to unequal counts.
            normalizer_weights = {}
            for seed in sorted({value[-1] for value in paired.values()}):
                sizes = [len(value[2]) for value in paired.values() if value[-1] == seed]
                minimum_batches, max_batches = min(sizes), max(sizes)
                counts = rng.poisson(1, size=(BOOTSTRAP_REPEATS, max_batches))
                empty = counts[:, :minimum_batches].sum(axis=1) == 0
                while np.any(empty):
                    counts[empty] = rng.poisson(1, size=(sum(empty), max_batches))
                    empty = counts[:, :minimum_batches].sum(axis=1) == 0
                normalizer_weights[seed] = counts

            def boot_log_z(logz, stream):
                counts = normalizer_weights[stream][:, :len(logz)]
                anchor = logz.max()
                return anchor + np.log((counts @ np.exp(logz - anchor)) / counts.sum(axis=1))

            c_kl, c_num, c_z, c_seed = paired["conditional"]
            for strategy in STRATEGIES[1:]:
                s_kl, s_num, s_z, s_seed = paired[strategy]
                native_draws = (native_bootstrap @ (s_num - c_num)) / bootstrap_mass
                gp_draws = boot_log_z(s_z, s_seed) - boot_log_z(c_z, c_seed)
                all_pairs[strategy].append({
                    "realisation": noise, "design": design,
                    "contrast": s_kl - c_kl, "native_bootstrap_sd": float(native_draws.std(ddof=1)),
                    "GP_bootstrap_sd": float(gp_draws.std(ddof=1)),
                    "native_batches": total_batches, "gp_batches": [len(s_z), len(c_z)],
                    "common_GP_batch_rng": s_seed == c_seed, "draws": native_draws + gp_draws,
                })
    result = {}
    for strategy, records in all_pairs.items():
        def summary(draws):
            return {"bootstrap_sd": float(np.std(draws, ddof=1)),
                    "integration_only_interval95": np.quantile(draws, [0.025, 0.975]).tolist()}

        stacked = []
        for record in records:
            draws = record.pop("draws")
            stacked.append(draws)
            record.update(summary(draws))
        medians = np.median(stacked, axis=0)
        result[strategy] = {"median_alt_minus_conditional": float(np.median([r["contrast"] for r in records])),
                            **summary(medians), "pairs": records}
    return {"draws": BOOTSTRAP_REPEATS, "seed": SEED,
            "method": "shared native whole-batch multinomial bootstrap across strategies and designs within each realisation; shared index Poisson bootstrap of GP normaliser batches across methods within each realisation/design, preserving reused batch seeds and unequal counts, with separately refitted GP streams resampled independently; independent resampling of native and GP; fixed designs",
            "scope": "Finite-population integration precision conditional on frozen GPs, observed data, priors and trained strategies, excluding experimental and design-sampling variation.",
            "results": result}


def rankings(production):
    audit = read(production / "verification/quadrature_sensitivity/audit.json")["cases"]
    result = {}
    for material in MATERIALS:
        with np.load(production / f"verification/quadrature_sensitivity/{material}_fixed_candidate_scores.npz") as archive:
            local = archive["original_scores"]
            small = np.stack([archive[f"IS32_repeat{i}_scores"] for i in range(10)])
            large = np.stack([archive[f"IS128_repeat{i}_scores"] for i in range(3)])
        anchor = np.median(large, axis=0)
        ordered = np.argsort(-anchor, kind="stable")
        winner = ordered[0]
        local_winner = np.argmax(local)

        def assess(replicates):
            orders = np.argsort(-replicates, axis=1, kind="stable")
            return {
                "overlap_with_median_IS128": {str(k): [int(len(set(order[:k]) & set(ordered[:k])))
                                                      for order in orders] for k in (1, 5, 10)},
                "median_IS128_winner_top1_5_10_counts": {
                    str(k): int(np.count_nonzero(np.any(orders[:, :k] == winner, axis=1))) for k in (1, 5, 10)},
                "median_IS128_winner_rank": [int(np.flatnonzero(order == winner)[0] + 1) for order in orders],
                "median_IS128_winner_score_to_replicate_best": (
                    replicates[:, winner] / replicates.max(axis=1)).tolist(),
                "median_IS128_winner_score_mean_SD": [float(replicates[:, winner].mean()),
                                                       float(replicates[:, winner].std(ddof=1))],
                "local_winner_score_to_replicate_best": (
                    replicates[:, local_winner] / replicates.max(axis=1)).tolist(),
            }

        original_groups = audit[material]["original_information"]
        group_eigenvalues = {name: np.linalg.eigvalsh(np.array(group["information"]))
                             for name, group in original_groups.items()}
        inverse_information = {name: 1 / (1 + max(0, eigenvalues[0]))
                               for name, eigenvalues in group_eigenvalues.items()}
        total_weight = sum(inverse_information.values())
        weak_groups = {}
        for name, eigenvalues in group_eigenvalues.items():
            stored = original_groups[name]
            np.testing.assert_allclose(eigenvalues, stored["eigenvalues"], rtol=0, atol=1e-10)
            cutoff = max(1, eigenvalues[0]) + 1e-8 * max(1, eigenvalues[-1])
            weak_rank = int(np.count_nonzero(eigenvalues <= cutoff))
            omega = inverse_information[name] / total_weight
            assert weak_rank == stored["weak_rank"]
            np.testing.assert_allclose(omega, stored["weight"], rtol=0, atol=1e-12)
            weak_groups[name] = {"weak_dimension": weak_rank, "eigenvalues": eigenvalues.tolist(),
                                 "normalised_group_weight": omega}

        result[material] = {
            "candidate_count": len(local),
            "original_checkpoint_additional_histories": audit[material]["epoch_before_query"],
            "original_local32_weak_groups": weak_groups, "local_winner_candidate_index": int(local_winner),
            "median_IS128_winner_candidate_index": int(winner),
            "median_IS128_relative_gap_between_rank_1_and_rank_k": {
                str(k): float(1 - anchor[ordered[k - 1]] / anchor[winner]) for k in (2, 5, 10)},
            "local32_top1_5_10_overlaps_with_median_IS128": {
                str(k): int(len(set(np.argsort(-local, kind="stable")[:k]) & set(ordered[:k])))
                for k in (1, 5, 10)},
            "IS32_repeats": assess(small), "IS128_repeats": assess(large),
        }
    return result


def mismatch_audit(supplement):
    ref = supplement / "kappa20_is/reference_v4"
    pop = ref / "reference_population.npz"
    with np.load(pop) as archive:
        states, weights = archive["z"], archive["weights"]
    batches = sorted(ref.glob("batch_*.npz"))
    with np.load(ref / "heldout_predictive_vectors.npz") as archive:
        draws, indices = archive["native_vectors"], archive["indices"]
        # The predictor's retained state record uses the frozen reference index.
        if "unit_states" in archive.files:
            np.testing.assert_array_equal(archive["unit_states"], states[indices])
        heldout_keys = archive.files
        np.testing.assert_array_equal(archive["unique_states"][archive["inverse"]], states[indices])
        np.testing.assert_array_equal(archive["unique_native_vectors"][archive["inverse"]], draws)
    output_csv = rows(ref / "extracted/heldout_curves.csv")
    displayed = draws[:, :21] * 20
    np.testing.assert_allclose(np.mean(displayed, axis=0), [float(r["mean"]) for r in output_csv[:21]], rtol=0, atol=2e-10)
    np.testing.assert_allclose(np.quantile(displayed, (0.025, 0.975), axis=0),
                              [[float(r[q]) for r in output_csv[:21]] for q in ("q025", "q975")], rtol=0, atol=2e-10)
    mean_stress = np.mean(draws[:, :21], axis=0) * 20
    with (ref / "extracted/physical_parameters.csv").open() as stream:
        basal = next(line for line in csv.DictReader(stream) if "basal_tau0" in line.values())
    for index, path in enumerate(batches):
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive["z"], states[index * 384:(index + 1) * 384])
    x = 15 + 10 * states[:, 0]
    cut = 3 * 384
    subsets = (slice(None), slice(0, cut), slice(cut, None))
    endpoints = [weighted_interval(x[part], weights[part]).tolist() for part in subsets]
    np.testing.assert_allclose(endpoints[0], [float(basal[k]) for k in ("q025", "q975")], rtol=0, atol=2e-10)
    return {"population": str(pop.relative_to(supplement)), "population_sha256": digest(pop),
            "interval_endpoints_pooled_first3_last4_MPa": endpoints,
            "heldout_archive_fields": heldout_keys,
            "heldout_mean_first_MPa": float(mean_stress[0]), "heldout_rows": len(output_csv),
            "exported_basal_tau0": basal}


def costs(hcp):
    startup_source = hcp / "startup_cost_union_development.json"
    startup = read(startup_source)
    assert startup["passed"] and startup["native_calls"] == 0
    noise = NOISES[0]
    native_startup = startup["reports"][str(noise)]["native_CPU_seconds_deduplicated"]
    causal_nodes = set(startup["reports"][str(noise)]["causal_nodes"])
    required_files = {
        name: meta for name, meta in startup["source_files"].items()
        if meta["dependency_node"] in causal_nodes
    }
    missing = [name for name in required_files if not (hcp / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"The per-request startup audit requires {len(required_files)} original records. "
            f"{len(missing)} are missing, including {missing[0]}. "
            "Use audit_case_and_chain_tables.py to verify Table 3 from the archived totals."
        )
    startup_paths = set()
    for source, metadata in required_files.items():
        path = hcp / source
        assert digest(path) == metadata["sha256"]
        records = read(path)
        filters = metadata["phase_filter"]
        selected = [record for record in records if filters is None or record["phase"] in filters]
        assert len(selected) == metadata["request_records"]
        startup_paths.update(Path(record["run_dir"]).name for record in selected)

    result = {}
    for method in ("da", "mh"):
        source = hcp / f"full/{noise}/sampling/conditional_17_{method}_marginal"
        report = read(source / "sampling_summary.json")
        ledger = read(source / "outer_execution_cost.json")
        requests = read(source / "native_requests_phase_01.json.gz")
        events = read(source / "native_events_phase_01.json.gz")
        selections = read(source / "outer_execution_native_selections.json")
        assert {entry["cost_basis"] for entry in events} == {"process_cpu_seconds"}
        assert not any(entry["cached"] for entry in events)
        sampling = fsum(entry["charged_cpu_seconds"] for entry in events)
        assert all(entry["cpu_time_measured"] for entry in events)
        assert len(requests) == len(selections)
        assert len(events) == ledger["history_requests"]
        assert ledger["cached_histories"] == 0
        assert all(not entry["cache_existed_at_request"] and entry["success"] for entry in requests)
        sample_paths = {Path(entry["run_dir"]).name for entry in requests}
        assert len(sample_paths) == len(requests)
        assert sample_paths == {Path(entry["run_dir"]).name for entry in selections}
        rejected_selections = {Path(rejection["error"].rsplit("receipt: ", 1)[1]).parent.name
                               for selected in selections for rejection in selected["rejected"]}
        # The event ledger retains both attempts for each rejected executable.
        # The selection ledger retains the path of the final failed attempt.
        rejected_count = len(events) - len(requests)
        assert rejected_count == 2 * len(rejected_selections)
        assert not (sample_paths & rejected_selections)
        overlaps = (sample_paths | rejected_selections) & startup_paths
        assert not overlaps
        np.testing.assert_allclose([sampling] * 2, [ledger["native_cost_seconds_actual"],
                                                   report["cost"]["native_cost_seconds_actual"]], rtol=0, atol=1e-7)
        minimum_ess = report["diagnostics"]["ess_min"]
        assert report["diagnostics"]["rhat_max"] < 1.01 and minimum_ess >= 400
        assert report["diagnostics"]["converged"]
        python_cpu = report["python_cpu_seconds"]
        result[method] = {
            "minimum_ESS": minimum_ess, "sampling_histories": len(events),
            "sampling_cache_hits": ledger["cached_histories"], "failed_sampling_attempts": rejected_count,
            "explicit_failed_selection_paths_checked": len(rejected_selections),
            "startup_selection_overlap": len(overlaps),
            "sampling_native_CPU_s": sampling, "sampling_Python_CPU_s": python_cpu,
            "sampling_only_native_CPU_s_per_min_ESS": sampling / minimum_ess,
            "shared_startup_plus_sampling_native_CPU_s_per_min_ESS": (sampling + native_startup) / minimum_ess,
            "shared_startup_native_plus_sampling_native_and_Python_CPU_s_per_min_ESS": (
                sampling + native_startup + python_cpu) / minimum_ess,
            "all_in_CPU_s_per_min_ESS": None,
        }
    return {"actual_shared_startup_native_CPU_s": native_startup,
            "shared_startup_source_sha256": digest(startup_source),
            "start_up_selection_paths_checked": len(startup_paths),
            "scope": "First realisation. Deduplicated native startup attempt receipt audit and exclusively fresh sampling events; original startup and sampling recorded selection paths tested for overlap and sampling event CPU sums replayed. Startup Python is partly replayed and historically incomplete.",
            "by_method": result}


def provenance(hcp, replay):
    figure_dir = replay / "figure_sources/data"
    curves = read(figure_dir / "datagraph_curves.json")
    marginals = [entry for entry in rows(figure_dir / "marginal_intervals.csv") if entry["material"] == "hcp"]
    case = read(hcp / "config.json")["case"]
    origins = {}
    for noise in NOISES:
        key = str(noise)
        origins[key] = {}
        paths = ("full", "stress_only")
        for variant in paths:
            base = hcp / f"{variant}/{noise}"
            pop = base / "reference/frozen/reference_population.npz"
            with np.load(pop) as archive:
                z, weights = archive["z"], archive["weights"]
            labels = case["parameter_names"]
            published_summary = base / "posterior_parameters.csv"
            summary = ({row["parameter"]: row for row in rows(published_summary)}
                       if published_summary.exists() else None)
            scale = case["tau_ref_MPa"]
            low, upper = np.array(case["lower"]) * scale, np.array(case["upper"]) * scale
            means = np.average(z, weights=weights, axis=0)
            bounds = np.stack([weighted_interval(z[:, i], weights) for i in range(len(labels))])
            for i, name in enumerate(labels):
                estimate = np.r_[means[i], bounds[i]]
                target_keys = ("mean", "q025", "q975")
                if summary is not None:
                    np.testing.assert_allclose(low[i] + estimate * (upper[i] - low[i]),
                                               [float(summary[name][label]) for label in target_keys], rtol=0, atol=2e-10)
                matching = [row for row in marginals if (row["noise_seed"], row["parameter"], row["population"])
                            == (key, name, "native" if variant == "full" else "stress")]
                if matching:
                    assert len(matching) == 1
                    np.testing.assert_allclose(estimate, [float(matching[0]["unit_" + label])
                                                          for label in target_keys], rtol=0, atol=2e-10)
            record = {"source": str(pop.relative_to(hcp)), "sha256": digest(pop),
                      "marginal_parameters_checked": len(labels),
                      "marginal_figure_entries_checked": sum(row["noise_seed"] == key and
                         row["population"] == ("native" if variant == "full" else "stress") for row in marginals)}
            if variant == "full":
                model = base / "training/conditional_17/query_48_GP_reference"
                gp_summary = read(model / "gp_reference_summary.json")
                with np.load(model / "gp_reference_population.npz") as surrogate:
                    assert gp_summary["status"] == "complete"
                    gp_z, gp_w = surrogate["z"], surrogate["weights"]
                    gp_ess = 1 / (gp_w @ gp_w)
                    np.testing.assert_allclose(gp_ess, gp_summary["ESS"], rtol=2e-9)
                    assert gp_ess >= 400
                    record["representative_conditional_17_basal_tau0"] = {
                        "original_reference_ESS": 1 / (weights @ weights), "independent_GP_ESS": gp_ess,
                        "original_q025_median_q975_MPa": weighted_interval(
                            low[0] + (upper[0] - low[0]) * z[:, 0], weights, (0.025, 0.5, 0.975)).tolist(),
                        "GP_q025_median_q975_MPa": weighted_interval(
                            low[0] + (upper[0] - low[0]) * gp_z[:, 0], gp_w, (0.025, 0.5, 0.975)).tolist(),
                    }
                heldout = base / "heldout_latent_predictive.npz"
                with np.load(heldout) as pred:
                    rng = np.random.default_rng(noise + 29731)
                    indices = rng.choice(len(z), 256, p=weights)
                    np.testing.assert_array_equal(pred["reference_indices"], indices)
                    np.testing.assert_array_equal(pred["unit_states"], z[indices])
                    displayed = pred["display_scale"] * pred["full_native_draws"]
                    mean = displayed.mean(axis=0)[:21]
                    lower, upper_stress = np.quantile(displayed[:, :21], (0.025, 0.975), axis=0)
                    np.testing.assert_allclose(mean, pred["mean"][:21], rtol=0, atol=2e-10)
                    record["heldout_resample_state_count"] = len(indices)
                    record["heldout_archive_sha256"] = digest(heldout)
                if noise == NOISES[0]:
                    curve_data = curves[f"hcp_prediction_{noise}"]
                    n = len(mean)
                    np.testing.assert_allclose(mean, curve_data[0]["y"], rtol=0, atol=2e-10)
                    np.testing.assert_allclose(curve_data[1]["y"], lower, rtol=0, atol=2e-10)
                    np.testing.assert_allclose(curve_data[2]["y"], upper_stress, rtol=0, atol=2e-10)
                    cal = base / "reference/frozen/native_calibration_vectors.npz"
                    with np.load(cal) as archive:
                        np.testing.assert_array_equal(archive["z"], z)
                        valid, vectors = archive["valid"], archive["full_native_vectors"]
                    np.testing.assert_allclose(weights[~valid], 0, rtol=0, atol=1e-15)
                    native_means = np.average(vectors[valid], weights=weights[valid], axis=0)
                    np.testing.assert_allclose(native_means.reshape(4, 33)[:, :n] * scale,
                                               [entry["y"] for entry in curves[f"hcp_calibration_{noise}"][::2]],
                                               rtol=0, atol=2e-10)
                    record["main_figure_4_point_checks"] = {"calibration_means": 84, "heldout_mean_and_bounds": 63}
                    record["calibration_vectors_sha256"] = digest(cal)
                    resolution = hcp / f"resolution/{noise}/posterior_paired_prediction"
                    same_draws = np.random.default_rng(noise + 81231).choice(len(z), 256, p=weights)
                    figure_changes = rows(replay / "analysis/data/hcp_resolution_reference.csv")
                    by_path = defaultdict(dict)
                    for path in sorted(resolution.glob("*__*.npz")):
                        variant_name, task = path.stem.split("__")
                        with np.load(path) as archived:
                            np.testing.assert_array_equal(archived["reference_indices"], same_draws)
                            np.testing.assert_array_equal(archived["unique_states"][archived["inverse"]],
                                                          z[same_draws])
                            by_path[task][variant_name] = archived["unique_native_response"][archived["inverse"]]
                    for entry in figure_changes:
                        vectors_at_task = by_path[entry["task"]]
                        change = np.mean(vectors_at_task[entry["variant"]] - vectors_at_task["base64_60"], axis=0)
                        span, scale_for_plot = {"stress": (slice(0, 21), scale), "texture": (slice(21, 30), 1),
                                                "ptr": (slice(30, 33), 1)}[entry["observable"]]
                        np.testing.assert_allclose(np.max(np.abs(change[span])) * scale_for_plot,
                                                   float(entry["max_abs_mean_change"]), rtol=0, atol=2e-10)
                    record["fixed_reference_resample"] = {
                        "draws": len(same_draws), "unique_states": len(np.unique(same_draws)),
                        "frozen_response_arrays_checked": sum(map(len, by_path.values())),
                        "resolution_summaries_checked": len(figure_changes),
                    }
            origins[key][variant] = record
    return origins


def stencil(hcp):
    comparison = hcp / "GP_native_jacobian_audit_arrays.npz"
    jacobians = {}
    with np.load(comparison) as archive:
        for noise in NOISES:
            source = hcp / f"full/{noise}/inference_warmup/native_covariance_repair_v3.npz"
            with np.load(source) as native:
                for index in range(2):
                    key = f"noise{noise}_fit{index+1}"
                    state = archive[f"{key}_unit_state"]
                    np.testing.assert_array_equal(state, native["fitted_states"][index])
                    a, b = archive[f"{key}_native_whitened_J"], archive[f"{key}_GP_whitened_J"]
                    np.testing.assert_array_equal(a, native["native_jacobians"][index])
                    lo, hi = np.maximum(1e-6, state - 0.012), np.minimum(1 - 1e-6, state + 0.012)
                    jacobians[key] = {"perturbations_clipped": int(sum((lo != state - 0.012) |
                                                                     (hi != state + 0.012))),
                                      "relative_Frobenius": float(np.linalg.norm(b - a) / np.linalg.norm(a)),
                                      "relative_block_Frobenius": {
                                         family: float(np.linalg.norm((b - a)[:, j:j+3]) /
                                                       np.linalg.norm(a[:, j:j+3]))
                                         for j, family in zip(range(0, 12, 3),
                                                             ("basal", "prismatic", "pyramidal", "twinning"))}}
    return {"step": 0.012, "state_count": len(jacobians), "matrix_rows": len(a),
            "source_sha256": digest(comparison), "states": jacobians,
            "scope": "Matched clipped endpoint secants. Supplied comparison matrices retain one step."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-output", type=Path, required=True, help="Full numerical archive: study/output")
    parser.add_argument("--section", choices=("kl", "other", "cost"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    production = args.study_output / "CMS_Production_20261116"
    supplement = args.study_output / "CMS_HCP_Supplement_20261120"
    hcp = production / "production/hcp"
    if args.section == "kl":
        report = {"paired_KL": batch_contrasts(hcp)}
    elif args.section == "cost":
        report = {"hcp_sampling_cost": costs(hcp)}
    else:
        report = {"ranking_scores": rankings(production), "basal_mismatch": mismatch_audit(supplement),
                  "hcp_figures": provenance(hcp, supplement / "paper_replay"), "hcp_derivatives": stencil(hcp)}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
