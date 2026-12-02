"""Extract the manuscript artwork and table inputs from the archived study capsule."""

import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_records(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def project_csv(source, target, columns):
    write_records(
        target, [{key: row[key] for key in columns.split()} for row in records(source)]
    )


def extract(capsule, output):
    output.mkdir(parents=True, exist_ok=True)
    study = capsule / "study/output"
    production = study / "CMS_Production_20261116/production"
    supplement = study / "CMS_HCP_Supplement_20261120"
    replay = supplement / "paper_replay"
    for name in [
        "datagraph_curves.json",
        "fcc_joint_marginal.csv",
        "bcc_matched_stress_density.csv",
        "bcc_matched_stress_density_receipt.json",
        "marginal_intervals.csv",
        "learning_risk_checkpoints.csv",
        "mechanism_error.csv",
        "hcp_channel_coverage.csv",
    ]:
        shutil.copyfile(replay / "figure_sources/data" / name, output / name)
    hcp = production / "hcp"
    project_csv(
        hcp / "native_resolution_predictive_effect.csv",
        output / "hcp_resolution.csv",
        "noise_seed variant task observable strain unit coarse_mean refined_mean mean_paired_difference",
    )
    project_csv(
        hcp / "full/20261116/heldout_latent_predictive.csv",
        output / "hcp_matched_predictions.csv",
        "observation_seed path observable strain unit mean q025 q975",
    )
    project_csv(
        supplement / "kappa20_is/reference_v4/extracted/heldout_curves.csv",
        output / "hcp_mismatched_predictions.csv",
        "task observable strain mean q025 q975 kappa20_generating_response",
    )
    shutil.copyfile(
        hcp / "resolution/20261116/generating_only/native_responses.npz",
        output / "hcp_generating_responses.npz",
    )
    shutil.copyfile(
        hcp / "full/20261116/heldout_latent_predictive.npz",
        output / "hcp_matched_predictions.npz",
    )
    metrics = []
    configurations = []
    case_index = json.loads((capsule / "case_index.json").read_text())
    for case in ["fcc", "bcc", "hcp"]:
        virtual = case_index[case.upper()]["virtual_observation_cases"][0]
        settings = json.loads((capsule / virtual["configuration"]).read_text())
        active = virtual["calibration_paths"]
        tasks = len(active)
        with np.load(capsule / virtual["observations"]) as observations:
            count = observations["values"].size
        stress_samples = settings["stress_samples"] * tasks
        texture_samples = (
            3 * len(settings["texture_strains"]) * tasks
            if settings["observation_set"] == "stress_texture_twin"
            else 0
        )
        twin_samples = (
            len(settings["texture_strains"]) * tasks
            if settings["twinning_model"] == "PTR"
            else 0
        )
        assert stress_samples + texture_samples + twin_samples == count
        if case == "fcc":
            with np.load(
                production
                / "fcc/noise_20261116/design_17/conditional/query_00_tension_x_gp.npz"
            ) as gp:
                pilot = len(gp["x"])
        elif case == "bcc":
            with np.load(production / "bcc/pilot_seed17.npz") as pilot_run:
                pilot = len(pilot_run["z"])
        else:
            pilot = json.loads(
                (
                    hcp / "full/20261116/training/conditional_17/training_summary.json"
                ).read_text()
            )["pilot_per_task"]
        all_rows = records(production / case / "learning_metrics.csv")
        budget = max(int(r["additional_histories"]) for r in all_rows)
        grains = {t["grains"] for t in settings["tasks"]}
        assert len(grains) == 1
        configurations.append(
            dict(
                material=case.upper(),
                law=settings["constitutive_model"],
                twinning=settings["twinning_model"],
                parameters=len(settings["parameter_names"]),
                orientations=grains.pop(),
                calibration_paths=" ".join(active),
                heldout_paths=" ".join(virtual["held_out_paths"]),
                stress_components=stress_samples,
                texture_components=texture_samples,
                PTR_components=twin_samples,
                stress_scale_MPa=settings["stress_noise"] * settings["tau_ref_MPa"],
                pilot_per_task=pilot,
                additional_histories=budget,
            )
        )
        for r in all_rows:
            if int(r["additional_histories"]) != budget:
                continue
            forward = r[
                "KL_reference_to_surrogate" if case == "fcc" else "KL_native_to_GPmean"
            ]
            reverse = r[
                "KL_surrogate_to_reference" if case == "fcc" else "KL_GPmean_to_native"
            ]
            assert r.get("KL_reliable", r.get("KL_forward_reliable")) == "True"
            metrics.append(
                dict(
                    material=case.upper(),
                    observation_seed=r.get("noise_seed", r.get("observation_seed")),
                    design_seed=r["design_seed"],
                    method=r["strategy"],
                    added=budget,
                    forward_KL=forward,
                    reverse_KL=reverse if case != "hcp" else "",
                )
            )
    write_records(output / "case_design.csv", configurations)
    write_records(output / "final_divergences.csv", metrics)
    diagnostics = json.loads((replay / "analysis/retained_results.json").read_text())[
        "hcp_sampling"
    ]
    startup = json.loads((replay / "analysis/second_sampling_cost.json").read_text())[
        "hcp_sampling_cost"
    ]["actual_shared_startup_native_CPU_s"]
    sampling = []
    for obs, label in [(1, "noise1"), (2, "noise2_original_checkpoint")]:
        for method in ["da", "mh"]:
            row = diagnostics[label][method]
            sampling.append(
                dict(
                    noise=obs,
                    method=method.upper(),
                    steps=row["steps_per_chain"],
                    warmup=row["burn_per_chain"],
                    rhat_max=row["rhat_max"],
                    minimum_ess=row["minimum_ess"],
                    native_cpu_seconds=row["native_cpu_seconds"],
                    shared_startup_seconds=startup if obs == 1 else "",
                )
            )
    write_records(output / "chain_diagnostics.csv", sampling)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "capsule", type=Path, help="Root directory of VPSC-Opt_CMS_Data_and_Code"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.capsule, args.output)
