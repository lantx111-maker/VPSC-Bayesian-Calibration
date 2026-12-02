#!/usr/bin/env python3
"""Audit manuscript tables and selected posterior provenance from the full numerical archive."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

BACKEND = Path(__file__).resolve().parents[1] / "code/study/VPSC-GUI-main/src"
sys.path.insert(0, str(BACKEND))
from vpsc_opt.diagnostics import chain_diagnostics, weak_summary

PILOT_RUNS = {
    "fcc": "fcc/noise_20261116/design_17/conditional",
    "bcc": "bcc/designs_20261116/seed17_conditional",
    "hcp": "hcp/full/20261116/training/conditional_17",
}
MATERIAL_CASES = {
    "fcc": "fcc/noise_20261116",
    "bcc": "bcc/observation_20261116",
    "hcp": "hcp/full/20261116",
}


def read_json(path):
    return json.loads(path.read_text())


def table1(production):
    records = {}
    for material, folder in MATERIAL_CASES.items():
        base = production / "production" / folder
        configuration = read_json(base / "case.json")
        tasks = configuration["tasks"]
        calibration = [task["name"] for task in tasks if task["role"] == "calibration"]
        heldout = [task["name"] for task in tasks if task["role"] == "prediction"]
        with (production / "production" / material / "learning_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            checkpoints = list(csv.DictReader(stream))
        pilot_folder = production / "production" / PILOT_RUNS[material]
        pilot_sizes = []
        output_sizes = []
        for name in calibration:
            with np.load(pilot_folder / f"query_00_{name}_gp.npz") as gp:
                pilot_sizes.append(len(gp["x"]))
                output_sizes.append(gp["y"].shape[1])
        assert len(set(pilot_sizes)) == 1
        pilot_total = sum(pilot_sizes)
        added = max(int(row["additional_histories"]) for row in checkpoints)
        records[material] = {
            "coefficients": configuration["parameter_names"],
            "groups": configuration["groups"],
            "initial_grains": tasks[0]["grains"],
            "texture_seed": tasks[0]["texture_seed"],
            "calibration_paths": calibration,
            "held_out_paths": heldout,
            "stress_error_amplitude_MPa": configuration["stress_noise"] * configuration["tau_ref_MPa"],
            "stress_samples_per_task": configuration["stress_samples"],
            "observables": configuration["observation_set"],
            "total_calibration_output_dimension": sum(output_sizes),
            "pilot_histories_total": pilot_total,
            "pilot_histories_per_task": pilot_total // len(calibration),
            "added_histories": added,
            "total_histories": pilot_total + added,
        }
    return records


def audit_chain(folder, groups, startup, study):
    summary = read_json(folder / "sampling_summary.json")
    saved = summary["diagnostics"]
    with np.load(folder / "chains.npz") as arrays:
        states = arrays["unit_chains"]
        burn = int(arrays["burn"].item())
        log_density = arrays["log_density"]
    assert states.shape[:2] == (4, summary["steps_per_chain"])
    assert log_density.shape == states.shape[:2] and np.all(np.isfinite(log_density))
    assert burn == summary["burn_per_chain"]
    retained = states[:, burn:]
    flat = retained.reshape(-1, retained.shape[-1])
    weights = np.full(len(flat), 1 / len(flat))
    computed = {"coordinates": chain_diagnostics(retained)}
    for group, definition in saved["mechanism_summary_definition"].items():
        projected, _, _ = weak_summary(flat, np.asarray(definition["information"]), groups[group], weights)
        computed[group] = chain_diagnostics(projected.reshape(*retained.shape[:2], -1))
    replay_differences = {}
    for metric in ("rhat", "bulk_ess", "tail_ess"):
        coordinate_expected = saved["diagnostics"]["coordinates"][metric]
        np.testing.assert_allclose(computed["coordinates"][metric], coordinate_expected,
                                   rtol=1e-9, atol=1e-9)
        replay_differences[metric] = max(
            float(np.max(np.abs(np.asarray(diagnostics[metric]) -
                                np.asarray(saved["diagnostics"][group][metric]))))
            for group, diagnostics in computed.items()
        )
    rhat = max(row["rhat_max"] for row in computed.values())
    ess = min(row["ess_min"] for row in computed.values())
    # Reprojecting mechanism summaries can permute floating-point rank ties.
    assert replay_differences["rhat"] < 5e-6
    assert replay_differences["bulk_ess"] < 5e-5
    assert replay_differences["tail_ess"] < 5e-5
    np.testing.assert_allclose([rhat, ess], [saved["rhat_max"], saved["ess_min"]],
                               rtol=1e-8, atol=1e-9)
    qualified = rhat < 1.01 and ess >= 400
    assert qualified == saved["converged"]
    cost = summary["cost"]
    assert cost["native_histories"] + cost["cached_histories"] == cost["history_requests"]
    native = cost["native_cost_seconds_actual"]
    return {
        "source": folder.relative_to(study).as_posix(),
        "steps_per_chain": states.shape[1], "burn_per_chain": burn, "rhat_max": rhat, "ess_min": ess,
        "qualified": qualified, "acceptance": summary["acceptance"],
        "historical_rhat_max": saved["rhat_max"], "historical_ess_min": saved["ess_min"],
        "maximum_component_replay_differences": replay_differences,
        "first_stage_acceptance": summary["stage1_acceptance"],
        "sampling_native_cpu_seconds": native, "shared_startup_native_cpu_seconds": startup,
        "sampling_native_cpu_per_ess": native / ess if qualified else None,
        "startup_and_sampling_native_cpu_per_ess": (startup + native) / ess if qualified and startup is not None else None,
        "sampling_cost_source": "archived original native execution ledger summary",
        "diagnostic_source": "complete saved chains and frozen mechanism-information matrices",
    }


def table3(study):
    production = study / "output/CMS_Production_20261116/production/hcp"
    supplement = study / "output/CMS_HCP_Supplement_20261120"
    startup = read_json(production / "startup_cost_union_development.json")["reports"]
    checkpoints = {}
    for seed in (20261116, 20261117):
        run = production / f"full/{seed}"
        groups = read_json(run / "case.json")["groups"]
        startup_record = startup[str(seed)]
        shared = startup_record["native_CPU_seconds_deduplicated"] if startup_record["all_native_CPU_measured"] else None
        stage = "sampling" if seed == 20261116 else "disk_recovery_20261120"
        for method in ("da", "mh"):
            checkpoints[f"{seed}_{method}"] = audit_chain(run / stage / f"conditional_17_{method}_marginal", groups, shared, study)
            if seed == 20261117:
                folder = supplement / f"noise_20261117/sealed_{method}"
                checkpoints[f"{seed}_{method}_sealed_extension"] = audit_chain(folder, groups, shared, study)
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_output", type=Path, help="Full numerical archive: study/output")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {
        "table1_virtual_cases": table1(args.study_output / "CMS_Production_20261116"),
        "table3_hcp_checkpoints": table3(args.study_output.parent),
        "native_solver_calls": 0,
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
