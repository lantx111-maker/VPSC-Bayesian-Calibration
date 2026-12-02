"""Find two archived BCC states with similar stress and different Tx density."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PATHS = ("tension_x", "shear_xy")
MASS_FRACTION = 0.95
STRESS_LIMIT_MPA = 1.0


def prepare(bcc, output):
    population = bcc / "reference_20261116/reference_population.npz"
    history_files = [bcc / "prediction_20261116" / f"native_reference_{path}_mechanism_density.npz"
                     for path in PATHS]
    with np.load(population) as source:
        z, logp, weights = (source[key] for key in ("z", "logp", "weights"))
    positive = np.flatnonzero(weights > 0)
    ordered = positive[np.argsort(-logp[positive], kind="stable")]
    target_mass = MASS_FRACTION * weights.sum()
    cutoff = np.searchsorted(np.cumsum(weights[ordered]), target_mass) + 1
    retained = np.sort(ordered[:cutoff])
    stress, density, strain = [], [], []
    for file in history_files:
        with np.load(file) as source:
            np.testing.assert_array_equal(source["z"], z)
            np.testing.assert_array_equal(source["weights"], weights)
            stress.append(source["stress_MPa"])
            density.append(source["density"])
            strain.append(source["grid"])
    np.testing.assert_array_equal(strain[0], strain[1])
    all_stress = np.concatenate(stress, axis=1)
    terminal_forest = density[0][:, -1, 0]

    matched_count = 0
    largest_gap = -1.0
    selected = None
    for position, row in enumerate(retained):
        remaining_rows = retained[position + 1:]
        max_stress_gap = np.max(np.abs(all_stress[remaining_rows] - all_stress[row]), axis=1)
        eligible_rows = remaining_rows[max_stress_gap <= STRESS_LIMIT_MPA]
        matched_count += eligible_rows.size
        if eligible_rows.size == 0:
            continue
        forest_gaps = np.abs(terminal_forest[eligible_rows] - terminal_forest[row])
        best = int(np.argmax(forest_gaps))
        if forest_gaps[best] > largest_gap:
            largest_gap = forest_gaps[best]
            selected = [int(row), int(eligible_rows[best])]
    if selected is None:
        raise ValueError("No eligible BCC pair met the stress tolerance.")

    output.mkdir(parents=True, exist_ok=True)
    table = output / "bcc_matched_stress_density.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "state", "native_row", "strain", "stress_MPa",
                         "forest_per_m2", "debris_per_m2"])
        for path, stress_values, density_values, grid in zip(PATHS, stress, density, strain):
            for label, row in zip(("A", "B"), selected):
                writer.writerows([path, label, row, x, s, f, d]
                                 for x, s, (f, d, _) in zip(grid, stress_values[row],
                                                           density_values[row]))
    a, b = selected
    report = {
        "noise_seed": 20261116,
        "native_calls": 0,
        "rows": len(weights),
        "positive_weight_rows": len(positive),
        "effective_reference_size": float(weights.sum()**2/np.dot(weights, weights)),
        "selection_rule": (
            "Sort positive-weight rows by descending native log target, breaking ties by source row. "
            "Retain the shortest prefix reaching 95% of posterior weight. Test all unordered "
            "pairs for maximum pointwise stress difference at most 1 MPa on each calibration "
            "path, then maximise the absolute final Tx forest-density gap, breaking ties by "
            "ascending lexicographic source row."
        ),
        "retained_rows": len(retained),
        "retained_weight_fraction": float(weights[retained].sum()/weights.sum()),
        "stress_limit_MPa": STRESS_LIMIT_MPA,
        "eligible_pairs": matched_count,
        "selected_zero_based_rows": selected,
        "selected_normalized_weights": (weights[selected]/weights.sum()).tolist(),
        "selected_native_log_targets": logp[selected].tolist(),
        "selected_unit_coordinates": z[selected].tolist(),
        "strains_per_path": len(strain[0]),
        "terminal_strain": float(strain[0][-1]),
        "maximum_stress_gap_MPa": {name: float(np.max(np.abs(values[a]-values[b])))
                                   for name, values in zip(PATHS, stress)},
        "root_mean_square_stress_gap_MPa": {
            name: float(np.sqrt(np.mean((values[a]-values[b])**2)))
            for name, values in zip(PATHS, stress)
        },
        "final_Tx_forest_and_debris_per_m2": density[0][selected, -1, :2].tolist(),
        "inputs_sha256": {str(path.relative_to(bcc)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in [population, *history_files]},
        "csv_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
    }
    (output / "bcc_matched_stress_density_receipt.json").write_text(
        json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bcc", type=Path, help="Path to the archived production/bcc directory")
    parser.add_argument("output", type=Path, help="Destination for the CSV and selection receipt")
    args = parser.parse_args()
    prepare(args.bcc, args.output)
