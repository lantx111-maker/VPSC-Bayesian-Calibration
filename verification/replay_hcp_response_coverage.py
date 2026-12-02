"""Reconstruct final HCP GP predictions and compare with disjoint archived responses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


NOISES = (20261116, 20261117)
GROUPS = {"stress": slice(0, 21), "texture": slice(21, 30), "PTR": slice(30, 33)}


def matern52(left, right, length_scale):
    distance = np.sqrt(np.sum(((left[:, None] - right[None, :]) / length_scale) ** 2, axis=-1))
    scaled = np.sqrt(5) * distance
    return (1 + scaled + scaled**2 / 3) * np.exp(-scaled)


def predict(checkpoint, states):
    x, y, mean = checkpoint["x"], checkpoint["y"], checkpoint["mean"]
    scale = checkpoint["length_scale"]
    np.testing.assert_allclose(mean, y.mean(axis=0), rtol=1e-13, atol=1e-13)
    gram = matern52(x, x, scale) + checkpoint["nugget"].item() * np.eye(len(x))
    factor = np.linalg.cholesky(gram)
    cross = matern52(x, states, scale)
    whitened_cross = np.linalg.solve(factor, cross)
    prediction = mean + whitened_cross.T @ np.linalg.solve(factor, y - mean)
    latent_scalar = 1 - np.sum(whitened_cross**2, axis=0)
    assert np.all(latent_scalar > 0)
    return prediction, np.sqrt(latent_scalar[:, None] * np.diag(checkpoint["output_covariance"]))


def block_metrics(standardised, native):
    absolute = np.abs(standardised)
    return {
        "components_per_history": standardised.shape[1],
        "native_range": [float(native.min()), float(native.max())],
        "coverage_90": float(np.mean(absolute <= 1.6448536269514722)),
        "coverage_95": float(np.mean(absolute <= 1.959963984540054)),
        "mean": float(np.mean(standardised)),
        "rms": float(np.sqrt(np.mean(standardised**2))),
        "median": float(np.median(standardised)),
        "q95_absolute": float(np.quantile(absolute, 0.95)),
    }


def gaussian_logpdf(prediction, observed, factor):
    white = np.linalg.solve(factor, (prediction - observed).T)
    logdet = 2 * np.log(np.diag(factor)).sum()
    return -0.5 * (np.sum(white**2, axis=0) + logdet + len(observed) * np.log(2 * np.pi))


def replay(production: Path):
    hcp = production / "production/hcp"
    serial = hcp / "observation_blocks.json"
    paths = json.loads(serial.read_text())
    sources = [serial]
    reports = {}
    for noise in NOISES:
        training = hcp / f"full/{noise}/training/conditional_17"
        reference = training / "query_48_original_GPposterior_validation.npz"
        provenance = reference.with_suffix(".json")
        p = json.loads(provenance.read_text())
        observations = hcp / f"observations_{noise}.npz"
        sources.extend((reference, provenance, observations))
        with np.load(reference) as validation, np.load(observations) as obs:
            states = validation["unit_states"]
            native = validation["native_calibration"]
            assert states.shape == (p["draws"], 12)
            assert native.shape == (p["draws"], len(paths) * 33)
            assert p["fed_back_to_inference_or_acquisition"] is False
            assert len(np.unique(states, axis=0)) == p["unique_original_states"]
            overlap = np.zeros(len(states), dtype=bool)
            predictions = np.empty_like(native)
            standardised = np.empty_like(native)
            train_counts = {}
            for path, block in paths.items():
                bounds = slice(block["start"], block["stop"])
                checkpoint_file = training / f"query_48_{path}_gp.npz"
                sources.append(checkpoint_file)
                with np.load(checkpoint_file) as checkpoint:
                    x = checkpoint["x"]
                    train_counts[path] = len(x)
                    # Entire-design disjointness, even if a state appeared only in another task's training set.
                    overlap |= (states[:, None] == x[None, :]).all(axis=-1).any(axis=-1)
                    prediction, standard_deviation = predict(checkpoint, states)
                predictions[:, bounds] = prediction
                standardised[:, bounds] = (native[:, bounds] - prediction) / standard_deviation
            assert sum(train_counts.values()) == 256
            factor = np.linalg.cholesky(obs["covariance"])
            for responses, archived in ((predictions, "GPmean_loglike"), (native, "original_loglike")):
                logpdf = gaussian_logpdf(responses, obs["values"], factor)
                np.testing.assert_allclose(logpdf, validation[archived], rtol=0, atol=1e-8)
            assert np.isfinite(standardised).all()
        retained = ~overlap
        assert retained.any()
        by_path = {path: {} for path in paths}
        by_group = {}
        for group, span in GROUPS.items():
            group_index = []
            for path, block in paths.items():
                index = list(range(block["start"] + span.start, block["start"] + span.stop))
                group_index.extend(index)
                by_path[path][group] = block_metrics(standardised[retained][:, index], native[retained][:, index])
            by_group[group] = block_metrics(standardised[retained][:, group_index], native[retained][:, group_index])
        reports[str(noise)] = {
            "draws": len(states),
            "draws_overlapping_final_gp_training": int(overlap.sum()),
            "disjoint_draws": int(retained.sum()),
            "unique_disjoint_states": len(np.unique(states[retained], axis=0)),
            "training_histories_by_path": train_counts,
            "by_path": by_path,
            "pooled_paths_by_output": by_group,
        }
    return {
        "scope": ("Pointwise latent GP intervals for native histories at draws from the GP-mean posterior "
                  "of design 17, each realisation. Draw multiplicity retained. Calibration paths at held-out "
                  "parameter states. Cz has no trained GP. Observation noise and query nugget excluded."),
        "solver_calls": 0,
        "realisations": reports,
        "input_sha256": {str(path.relative_to(production)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sources},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path, help="Path to CMS_Production_20261116")
    print(json.dumps(replay(parser.parse_args().production), indent=2, allow_nan=False))
