"""Reconstruct the prior-candidate exploration ranking for HCP design 17."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import qmc

from replay_hcp_response_coverage import matern52


NOISES = (20261116, 20261117)
ACTIVE_RULES = ("conditional", "density", "joint")
PATHS = ("tension_x", "compression_x", "tension_z", "shear_xy")
DESIGN = 17


def task_variance(checkpoint, candidates, precision):
    x = checkpoint["x"]
    scale = checkpoint["length_scale"]
    nugget = checkpoint["nugget"].item()
    factor = np.linalg.cholesky(matern52(x, x, scale) + nugget * np.eye(len(x)))
    cross = solve_triangular(factor, matern52(x, candidates, scale), lower=True)
    scalar = np.maximum(1.0 - np.sum(cross**2, axis=0), 0.0) + nugget
    return scalar * np.trace(precision @ checkpoint["output_covariance"])


def historical_costs(events):
    costs = {}
    for task in PATHS:
        times = [event.get("historical_wall_seconds", event["wall_seconds"])
                 for event in events if event["task"] == task]
        positive = [value for value in times if value > 0]
        costs[task] = float(np.median(positive)) if positive else 1.0
    return costs


def replay(production):
    hcp = production / "production/hcp"
    files = {}

    def keep(path):
        files[path.relative_to(production).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    blocks = json.loads(keep(hcp / "observation_blocks.json").read_text())
    cohorts = {}
    all_rows = []
    for noise in NOISES:
        with np.load(keep(hcp / f"observations_{noise}.npz")) as obs:
            precision = np.linalg.inv(obs["covariance"])
        for rule in ACTIVE_RULES:
            folder = hcp / f"full/{noise}/training/{rule}_{DESIGN}"
            logs = json.loads(keep(folder / "acquisition.json").read_text())
            pilot = json.loads(keep(folder / "pilot_checkpoint.json").read_text())
            with gzip.open(keep(folder / "native_events.json.gz"), "rt") as stream:
                events = json.load(stream)
            assert len(events) == logs[-1]["cost_snapshot"]["history_requests"]

            past = pilot["cost"]["history_requests"]
            case_rows = []
            for row in logs:
                epoch = row["epoch"]
                costs = historical_costs(events[:past])
                past = row["cost_snapshot"]["history_requests"]
                if not row["exploration"]:
                    continue
                candidates = qmc.LatinHypercube(12, seed=DESIGN + 1000 + epoch - 1).random(19)
                numerator = {}
                for task in PATHS:
                    info = blocks[task]
                    region = slice(info["start"], info["stop"])
                    with np.load(keep(folder / f"query_{epoch - 1:02d}_{task}_gp.npz")) as checkpoint:
                        numerator[task] = task_variance(checkpoint, candidates, precision[region, region])
                maxima = {task: float(np.max(numerator[task])) for task in PATHS}
                score_by_task = {task: maxima[task] / costs[task] for task in PATHS}
                winning_task = max(score_by_task, key=score_by_task.get)
                winning_candidate = int(np.argmax(numerator[winning_task]))
                assert winning_task == row["task"], (noise, rule, epoch, row["task"], score_by_task)
                np.testing.assert_array_equal(candidates[winning_candidate], row["z"])
                assert math.isclose(costs[winning_task], row["estimated_cost"], rel_tol=0, abs_tol=1e-12)
                assert math.isclose(score_by_task[winning_task], row["score"], rel_tol=1e-10, abs_tol=1e-8)
                case_rows.append({
                    "query": epoch, "cost_rank_winner": winning_task,
                    "equal_cost_winner": max(maxima, key=maxima.get),
                    "peak_precision_weighted_variance": maxima,
                    "recorded_history_median_wall_seconds": costs,
                    "peak_exploration_score": score_by_task,
                    "winner_coordinate_index": winning_candidate,
                    "logged_score": row["score"],
                })
            assert len(case_rows) == 29
            cohorts[f"{noise}/{rule}"] = case_rows
            all_rows.extend(case_rows)
    return {
        "solver_calls": 0, "design_seed": DESIGN, "run_count": len(cohorts),
        "exploration_decisions": len(all_rows),
        "cost_rank_winner_counts": dict(Counter(row["cost_rank_winner"] for row in all_rows)),
        "equal_cost_winner_counts": dict(Counter(row["equal_cost_winner"] for row in all_rows)),
        "task_changed_under_equal_cost": sum(row["cost_rank_winner"] != row["equal_cost_winner"] for row in all_rows),
        "median_peak_precision_weighted_variance": {
            path: float(np.median([row["peak_precision_weighted_variance"][path] for row in all_rows]))
            for path in PATHS
        },
        "median_cold_wall_estimate_seconds": {
            path: float(np.median([row["recorded_history_median_wall_seconds"][path] for row in all_rows]))
            for path in PATHS
        },
        "max_abs_replayed_score_error": max(abs(row["peak_exploration_score"][row["cost_rank_winner"]]
                                                  - row["logged_score"]) for row in all_rows),
        "scope": ("All exploration decisions from design seed 17 for three active rules and two observation "
                  "realisations. The equal-cost rescore holds the prior candidates, GP fits and covariance fixed."),
        "per_run": cohorts,
        "inputs_sha256": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.production), indent=2))


if __name__ == "__main__":
    main()
