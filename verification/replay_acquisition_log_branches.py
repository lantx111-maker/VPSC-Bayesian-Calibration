"""Audit the realised acquisition branches, tasks and logged scores without solver calls."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median


MATERIALS = {
    "fcc": (32, 12, ("tension_x", "shear_xy")),
    "bcc": (56, 24, ("tension_x", "shear_xy")),
    "hcp": (208, 48, ("tension_x", "compression_x", "tension_z", "shear_xy")),
}
RULES = ("conditional", "density", "joint", "space_filling")
BRANCHES = ("score", "scheduled", "quadratic", "latin_hypercube")
NOISES = (20261116, 20261117)
SEEDS = (17, 29, 43, 61, 89)


def run_directory(material, noise, seed, rule):
    return {
        "fcc": Path(f"fcc/noise_{noise}/design_{seed}/{rule}"),
        "bcc": Path(f"bcc/designs_{noise}/seed{seed}_{rule}"),
        "hcp": Path(f"hcp/full/{noise}/training/{rule}_{seed}"),
    }[material]


def replay(production: Path):
    sources = {}
    materials = {}
    histories = 0
    for material, (pilot, added, paths) in MATERIALS.items():
        rules = {}
        for rule in RULES:
            path_counts = {branch: Counter() for branch in BRANCHES}
            score_error = []
            shares = []
            schedules_with_both_conditions = 0
            cohorts = {}
            for noise in NOISES:
                for seed in SEEDS:
                    path = Path("production") / run_directory(material, noise, seed, rule) / "acquisition.json"
                    raw = (production / path).read_bytes()
                    sources[str(path)] = hashlib.sha256(raw).hexdigest()
                    rows = json.loads(raw)
                    if [row["epoch"] for row in rows] != list(range(1, added + 1)):
                        raise ValueError(f"Missing, extra or reordered epochs in {path}")
                    cohorts[f"{noise}/{seed}"] = []
                    for row in rows:
                        epoch, task = row["epoch"], row["task"]
                        if task not in paths:
                            raise ValueError(f"Unexpected calibration task in {path}:{epoch}: {task}")
                        quadratic = row["quadratic_risk"]
                        relative = abs(quadratic - row["risk"]) / max(quadratic, 1e-12)
                        if not math.isclose(relative, row["audit_relative_difference"], rel_tol=1e-13, abs_tol=1e-15):
                            raise ValueError(f"Risk audit mismatch in {path}:{epoch}")
                        trigger = epoch % 2 == 0 and relative > 0.2
                        if rule == "space_filling":
                            branch = "latin_hypercube"
                            if task != paths[(epoch - 1) % len(paths)] or row["score"] != 0:
                                raise ValueError(f"Unexpected LHS task or score in {path}:{epoch}")
                        elif epoch % 5 == 0:
                            branch = "scheduled"
                            schedules_with_both_conditions += trigger
                        elif trigger:
                            branch = "quadratic"
                        else:
                            branch = "score"
                        # Historical LHS records also set this boolean, but bypass the active variance rule.
                        if row["exploration"] != (branch != "score"):
                            raise ValueError(f"Branch mismatch in {path}:{epoch}")
                        path_counts[branch][task] += 1
                        cohorts[f"{noise}/{seed}"].append([branch, task])
                        if branch == "score":
                            density = row["delta_risk"] / max(row["risk"], 1e-12)
                            mechanism = row["delta_moment"] / max(row["moment_risk"], 1e-12)
                            benefit = density if rule == "density" else density + mechanism
                            expected_score = benefit / row["estimated_cost"]
                            if not math.isclose(expected_score, row["score"], rel_tol=1e-12, abs_tol=1e-12):
                                raise ValueError(f"Score mismatch in {path}:{epoch}")
                            score_error.append(abs(expected_score - row["score"]))
                            if rule != "density":
                                shares.append(mechanism / benefit)
                    histories += len(rows)
            report = {
                "paths_by_branch": {branch: {path: counts[path] for path in paths}
                                    for branch, counts in path_counts.items()},
                "branch_totals": {branch: counts.total() for branch, counts in path_counts.items()},
                "scheduled_epochs_also_satisfying_quadratic_test": schedules_with_both_conditions,
                "max_abs_logged_score_error": max(score_error, default=None),
                "decision_order_by_noise_and_design_seed": cohorts,
            }
            if shares:
                report["selected_score_mechanism_share_median"] = median(shares)
                report["selected_score_mechanism_share_above_half"] = sum(share > 0.5 for share in shares)
            rules[rule] = report
        materials[material] = {"paths": paths, "shared_pilot_histories_per_record": pilot,
                               "added_histories_per_rule_and_record": added, "rules": rules}
    return {
        "scope": ("Logged decisions classified by branch, with scheduled precedence. "
                  "Scores reconstituted for recorded score-based choices; unselected scores were not recomputed."),
        "solver_calls": 0,
        "logs": len(sources),
        "added_histories": histories,
        "materials": materials,
        "log_sha256": sources,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path, help="Path to CMS_Production_20261116")
    print(json.dumps(replay(parser.parse_args().production), indent=2, allow_nan=False))
