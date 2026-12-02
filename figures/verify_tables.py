"""Recompute the three manuscript tables and compare with their printed entries."""

import csv
import re
from decimal import Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def rows(name):
    with (HERE / "inputs" / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def table(number):
    body = (
        (HERE / "tables" / f"table{number}.tex")
        .read_text()
        .split(r"\midrule", 1)[1]
        .split(r"\bottomrule", 1)[0]
    )
    return [
        [c.strip() for c in row.split("&")]
        for s in body.replace(r"\addlinespace", "").split(r"\\")
        if (row := s.strip())
    ]


def numeric(cell, values):
    tokens = NUMBER.findall(cell)
    assert len(tokens) == len(values), (cell, values)
    for token, value in zip(tokens, values):
        place = Decimal(token).as_tuple().exponent
        assert abs(float(token) - value) <= 0.50001 * 10**place, (token, value)
    if not tokens:
        assert cell in ("", "---"), cell


def cases():
    materials = rows("case_design.csv")
    printed = table(1)
    assert len(printed) == len(materials) == 3
    short = {
        "tension_x": "Tx",
        "shear_xy": "Sxy",
        "compression_x": "Cx",
        "tension_z": "Tz",
        "compression_z": "Cz",
        "plane_strain": "PS",
    }
    law_names = {
        ("voce", "none"): "Voce slip",
        ("dislocation_density", "none"): "Forest and debris slip",
        ("voce", "PTR"): "Voce slip and extension twinning",
    }
    for row, cells in zip(materials, printed):
        active = row["calibration_paths"].split()
        assert row["material"] == cells[0]
        assert (
            cells[1]
            == f"{law_names[row['law'], row['twinning']]} ({row['parameters']})"
        )
        numeric(cells[2], [int(row["orientations"])])
        path_names = (
            ", ".join(short[p] for p in active)
            + " $\\rightarrow$ "
            + ", ".join(short[p] for p in row["heldout_paths"].split())
        )
        assert cells[3] == path_names
        components = [int(row["stress_components"]), float(row["stress_scale_MPa"])]
        components.extend(
            v for k in ["texture_components", "PTR_components"] if (v := int(row[k]))
        )
        numeric(cells[4], components)
        pilot = int(row["pilot_per_task"])
        added = int(row["additional_histories"])
        numeric(cells[5], [pilot, len(active), added, pilot * len(active) + added])
    print(
        "Table 1: cases, paths, observation components and 44/80/256-history budgets agree."
    )


def divergences():
    source = rows("final_divergences.csv")
    printed = iter(table(2))
    methods = [
        ("conditional", "Conditional"),
        ("density", "Density risk"),
        ("joint", "Joint group"),
        ("space_filling", "Latin hypercube"),
    ]
    expected_seeds = {
        (obs, design)
        for obs in ("20261116", "20261117")
        for design in ("17", "29", "43", "61", "89")
    }
    for case in ["FCC", "BCC", "HCP"]:
        scale = 1000.0 if case == "FCC" else 1.0
        for method, label in methods:
            current = [
                r for r in source if r["material"] == case and r["method"] == method
            ]
            pairs = sorted(
                current, key=lambda r: (r["observation_seed"], r["design_seed"])
            )
            assert (
                len(pairs) == 10
                and {(r["observation_seed"], r["design_seed"]) for r in pairs}
                == expected_seeds
            )
            cells = next(printed)
            assert cells[1] == label
            forward = np.array([float(r["forward_KL"]) * scale for r in pairs])
            reverse = [float(r["reverse_KL"]) * scale for r in pairs if r["reverse_KL"]]
            numeric(cells[2], [np.median(forward)])
            numeric(cells[3], [np.median(reverse)] if reverse else [])
            if method == "conditional":
                baseline = forward
                assert cells[0].startswith(case)
                numeric(cells[4], [])
                numeric(cells[5], [])
            else:
                delta = forward - baseline
                q1, median, q3 = np.quantile(delta, [0.25, 0.5, 0.75])
                numeric(cells[4], [median, q1, q3])
                numeric(cells[5], [np.sum(delta > 0)])
                if case == "BCC" and method == "density":
                    assert (
                        np.sum(delta < 0),
                        np.sum(delta == 0),
                        np.sum(delta > 0),
                    ) == (7, 1, 2)
    assert next(printed, None) is None
    print(
        "Table 2: 120 final-budget fits, paired quartiles, medians and strict wins agree."
    )


def sampling():
    data = rows("chain_diagnostics.csv")
    printed = table(3)
    assert len(data) == len(printed) == 4
    for row, cells in zip(data, printed):
        assert [row["noise"], row["method"]] == cells[:2] and int(row["warmup"]) == 300
        ess = float(row["minimum_ess"])
        rhat = float(row["rhat_max"])
        cpu = float(row["native_cpu_seconds"])
        for cell, value in zip(cells[2:6], [int(row["steps"]), rhat, ess, cpu]):
            numeric(cell, [value])
        qualified = rhat < 1.01 and ess >= 400
        assert ("Met" if qualified else "Unmet") == cells[8]
        numeric(cells[6], [cpu / ess] if qualified else [])
        numeric(
            cells[7],
            [(cpu + float(row["shared_startup_seconds"])) / ess] if qualified else [],
        )
    print(
        "Table 3: chain diagnostics, qualification and both native CPU/ESS columns agree."
    )


if __name__ == "__main__":
    cases()
    divergences()
    sampling()
