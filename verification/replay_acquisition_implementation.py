"""Replay the manuscript acquisition definitions against the frozen Python source."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def replay(study: Path) -> dict:
    source = study / "VPSC-GUI-main/src"
    sys.path.insert(0, str(source))
    from vpsc_opt.campaign import select_query
    from vpsc_opt.gp import BlockGP

    train_x = np.array([[0.05], [0.37], [0.68], [0.94]])
    train_y = np.array([[1.0, 0.0], [0.8, 0.0], [1.7, 0.0], [1.45, 0.0]])
    gp = BlockGP(length_scale=0.35).fit(train_x, train_y, optimise=False)
    empirical_covariance = np.cov(train_y, rowvar=False)
    floor = 1e-10 * np.maximum(1.0, np.abs(train_y.mean(axis=0))) ** 2
    output_covariance = 0.9 * empirical_covariance + 0.1 * np.diag(
        np.maximum(np.diag(empirical_covariance), floor)
    )
    np.testing.assert_allclose(gp.B, output_covariance, atol=1e-18, rtol=1e-12)

    states = np.array([[0.16], [0.49], [0.81]])
    candidates = np.array([[0.16], [0.50], [0.96], [0.96]])
    weights = np.array([0.2, 0.5, 0.3])
    gradient = np.array([[1.0, 0.0], [-0.2, 3.0], [0.9, 1.0]])
    coordinates = states[:, 0] - np.sum(weights * states[:, 0])
    summary = np.column_stack([coordinates, coordinates**2])
    summary -= np.sum(weights[:, None] * summary, axis=0)
    summary_metric = np.array([[4.0, 0.3], [0.3, 10.0]])
    summaries = [{"psi": summary, "omega": 1.0, "W": summary_metric}]
    prior = gp.kernel(train_x, train_x) + gp.nugget * np.eye(len(train_x))

    def latent(a, b):
        return gp.kernel(a, b) - gp.kernel(a, train_x) @ np.linalg.solve(
            prior, gp.kernel(train_x, b)
        )

    log_cov = latent(states, states) * (gradient @ output_covariance @ gradient.T)
    risk_scale = max(0.5 * (weights @ np.diag(log_cov) - weights @ log_cov @ weights), 1e-12)
    summary_operator = weights[:, None] * summary
    summary_covariance = summary_operator.T @ log_cov @ summary_operator
    summary_scale = max(np.trace(summary_metric @ summary_covariance), 1e-12)
    cost = 2.3
    observation_precision = np.diag([2.0, 10.0])
    problem = SimpleNamespace(
        tasks=[{"name": "history", "path": "load"}],
        gps={"history": gp},
        slices={"load": slice(None)},
        observation=SimpleNamespace(precision=observation_precision),
    )

    predicted = {0.0: [], 1.0: [], "explore": []}
    for candidate in candidates:
        location = candidate[np.newaxis, :]
        v = (max(float(latent(location, location)[0, 0]), 0.0) + gp.nugget) * output_covariance
        np.testing.assert_allclose(gp.query_variance(candidate), v, rtol=1e-10, atol=1e-18)
        h = latent(states, location) * (gradient @ output_covariance)
        h_centered = h - weights @ h
        density_gain = 0.5 * np.sum(weights * np.sum(h_centered * np.linalg.solve(v, h_centered.T).T, axis=1))
        summary_cross_cov = summary_operator.T @ h
        summary_gain = np.trace(summary_metric @ summary_cross_cov @ np.linalg.solve(v, summary_cross_cov.T))
        for beta in (0.0, 1.0):
            predicted[beta].append((density_gain / risk_scale + beta * summary_gain / summary_scale) / cost)
        predicted["explore"].append(np.trace(observation_precision @ v) / cost)

    comparison = {}
    for mode, scores in predicted.items():
        first_index = 2 if mode == "explore" else 0
        winner = first_index + int(np.argmax(scores[first_index:]))
        choice = select_query(
            problem, states, weights, candidates, {"history": cost}, summaries,
            {"history": gradient}, log_cov, beta=1.0 if mode == "explore" else mode,
            explore=mode == "explore", prior_start=2,
        )
        np.testing.assert_equal(choice["z"], candidates[winner])
        np.testing.assert_allclose(choice["score"], scores[winner], atol=1e-13, rtol=1e-10)
        comparison[str(mode)] = {"winning_index": winner, "score": float(choice["score"])}

    voce = {
        "fcc": [[20, 30, 160, 10]],
        "hcp": [[50, 40, 200, 16], [20, 30, 160, 10], [80, 60, 240, 20], [36, 20, 120, 6]],
    }
    scale = 1000 ** (1 / 20)
    input_rows = {}
    for material, expected in voce.items():
        for case in sorted((study / "generating_inputs" / material).glob("*/crystal.sx")):
            coefficients = np.array([
                [float(value) for value in line.split()[:4]]
                for line in case.read_text().splitlines() if "tau0x,tau1x" in line.lower()
            ])
            # FCC's template keeps one inactive twin-family record.
            if material == "fcc":
                np.testing.assert_equal(coefficients[1:], [[1.0, 0.0, 0.0, 0.0]])
                coefficients = coefficients[:1]
            np.testing.assert_allclose(coefficients, np.asarray(expected) * scale, rtol=1e-11)
            input_rows[f"{material}/{case.parent.name}"] = len(coefficients)
    if set(voce) != {name.split("/")[0] for name in input_rows} or len(input_rows) != 8:
        raise ValueError("Expected eight generating Voce input decks")

    return {
        "source_sha256": {
            filename: hashlib.sha256((source / "vpsc_opt" / filename).read_bytes()).hexdigest()
            for filename in ("campaign.py", "diagnostics.py", "gp.py", "cases.py", "space.py")
        },
        "queried_latent_and_observation_nugget_checks": len(candidates),
        "normalisers": {"s_R": float(risk_scale), "s_M": float(summary_scale)},
        "matched_scores": comparison,
        "voce_reference_rate_multiplier": scale,
        "voce_decks_verified": input_rows,
        "solver_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.study), indent=2, allow_nan=False))
