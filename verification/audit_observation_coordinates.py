#!/usr/bin/env python3
"""Audit the HCP prior edge and equivalent strain from compact original-solver records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

def file_record(path, study_output):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"file": path.relative_to(study_output).as_posix(), "sha256": digest}


def read_population(path):
    with np.load(path) as records:
        coordinates = records["z"]
        weights = records["weights"]
        np.testing.assert_allclose(weights, softmax(records["logp"] - records["logq"]), atol=1e-12, rtol=1e-12)
    outside = np.any((coordinates < 0) | (coordinates > 1), axis=1)
    assert np.all(weights[outside] == 0)
    return coordinates, weights


def edge_statistics(x, weights, lower, upper):
    weights = weights / weights.sum()
    order = np.argsort(x)
    q025, q975 = np.interp([.025, .975], np.cumsum(weights[order]) - .5 * weights[order], x[order])
    return {
        "draws": len(x),
        "mean_MPa": float(weights @ x),
        "interval95_MPa": [float(q025), float(q975)],
        "upper_limit_minus_q975_MPa": float(upper - q975),
        "interval_lower_minus_generating_MPa": float(q025 - (upper + lower) / 2),
        "probability_above_threshold_MPa": {str(t): float(weights[x > t].sum()) for t in (24, 24.5, 24.9)},
    }


def prior_edge(study_output):
    reference = study_output / "CMS_Production_20261116/production/hcp"
    mismatch_root = study_output / "CMS_HCP_Supplement_20261120/kappa20_is/reference_v4"
    config_path = reference / "config.json"
    case = json.loads(config_path.read_text())["case"]
    j = case["parameter_names"].index("basal_tau0")
    setting = next(item for item in case["parameter_settings"] if item["name"] == "basal_tau0")
    lower, upper = [setting[key] * setting["display_scale"] for key in ("lower", "upper")]
    assert (lower, upper) == (15, 25)
    path = mismatch_root / "reference_population.npz"
    coordinates, weights = read_population(path)
    files = sorted(mismatch_root.glob("batch_*.npz"))
    with_batches = []
    for batch_file in files:
        with np.load(batch_file) as batch:
            with_batches.append(batch["z"])
    np.testing.assert_array_equal(coordinates, np.concatenate(with_batches))
    assert len(files) == 7
    split = sum(map(len, with_batches[:3]))
    groups = {"pooled": slice(None), "first_three": slice(0, split), "last_four": slice(split, None)}
    mismatch = lower + (upper - lower) * coordinates[:, j]
    nominal_path = reference / "full/20261116/reference/frozen/reference_population.npz"
    nominal, nominal_weights = read_population(nominal_path)
    nominal = lower + (upper - lower) * nominal[:, j]
    return {
        "configuration": file_record(config_path, study_output),
        "support_MPa": [lower, upper],
        "mismatch_source": file_record(path, study_output),
        "mismatch_batches": [file_record(batch, study_output) for batch in files],
        "mismatch": {name: edge_statistics(mismatch[group], weights[group], lower, upper)
                     for name, group in groups.items()},
        "nominal_source": file_record(nominal_path, study_output),
        "nominal_pooled": edge_statistics(nominal, nominal_weights, lower, upper),
    }


def observations(study_output):
    audit = {}
    source = study_output / "CMS_Production_20261116" / "verification" / "capacity_equality"
    for native in sorted(source.glob("*/original/*/STR_STR.OUT")):
        run = native.parent
        config = json.loads((run / "receipt.json").read_text())
        task = config["task"]
        header = native.read_text().splitlines()[0].split()
        raw = np.loadtxt(native, skiprows=1)
        columns = {key: raw[:, i] for i, key in enumerate(header)}
        tensor = np.zeros((len(raw), 3, 3))
        for i in range(3):
            for j in range(i, 3):
                tensor[:, i, j] = tensor[:, j, i] = columns[f"E{i + 1}{j + 1}"]
        increments = np.diff(tensor, axis=0, prepend=np.zeros((1, 3, 3)))
        traceless = increments - np.trace(increments, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        kinematic = np.cumsum(np.linalg.norm(traceless, axis=(1, 2)) * np.sqrt(2 / 3))
        assert np.all(np.diff(kinematic) > 0)
        with np.load(run / "response.npz") as saved:
            np.testing.assert_array_equal(raw, saved["native_stress"])
            x = saved["strain"]
            scale = 20
            sampled = np.interp(x, kinematic, columns["Svm"] / scale)
            stress = saved["stress"]
            np.testing.assert_allclose(sampled, stress, rtol=0, atol=1e-12)
            density = run / "DIS_DEN.OUT"
            if density.is_file():
                densities = np.loadtxt(density, skiprows=1)
                np.testing.assert_array_equal(densities, saved["dislocation_density"])
                assert np.all(densities[:, 1:] >= 0)
        audit[f"{native.parents[2].name}/{task['name']}"] = {
            "native": file_record(native, study_output),
            "compact": file_record(run / "response.npz", study_output),
            "rows": len(raw),
            "observation_samples": len(x),
            "maximum_abscissa_difference_vs_printed_Evm": float(np.max(np.abs(kinematic - columns["Evm"]))),
            "maximum_sampled_stress_difference_MPa": float(np.max(np.abs(sampled - stress)) * scale),
        }
    assert len(audit) == 11
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_output", type=Path, help="Full numerical archive: study/output")
    args = parser.parse_args()
    report = {"prior_edge": prior_edge(args.study_output),
              "native_observation_map": observations(args.study_output)}
    print(json.dumps(report, indent=2))
