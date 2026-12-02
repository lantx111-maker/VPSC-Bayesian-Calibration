"""Exact original HCP12 κ=20 likelihood with isolated, resumable native runs."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRODUCTION = HERE.parents[1] / "CMS_Production_20261116"
HCP = PRODUCTION / "production/hcp"
OBSERVATION = HCP / "resolution/20261116/mismatch_observations_texture_kappa20.npz"
HISTORICAL = HCP / "mismatch/texture_kappa20"
sys.path[:0] = [str(HCP), str(PRODUCTION / "reproducibility")]

import numpy as np
from scipy.special import expit, logit, logsumexp

import hcp_native
from hcp_inference import LogitStudentMixture, load_target
from hcp_native_slots import native_slot
from production_common import importance_weights, json_safe, save_json, weighted_summary
from production_hcp import proposal_from
from vpsc_opt.likelihood import GaussianObservation


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_arrays(path, **arrays):
    temp = path.with_suffix(".new")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def target_for(directory):
    caches = directory / "native_work"
    os.environ["HCP_NATIVE_CACHE_DIRECTORY"] = str(caches)
    hcp_native.native_slot = partial(native_slot, directory=HERE.parent / "native_slots")
    target = load_target()
    target.compact = False
    with np.load(OBSERVATION) as alt, np.load(HCP / "observations_20261116.npz") as nom:
        np.testing.assert_allclose(alt["values"] - alt["generating"], nom["values"] - nom["generating"],
                                   rtol=0, atol=2e-14)
        np.testing.assert_array_equal(alt["covariance"], nom["covariance"])
        target.obs = GaussianObservation(alt["values"], alt["covariance"])
        target.L = np.linalg.cholesky(target.obs.covariance)
        target.generating_responses = alt["generating"]
    original_case = json.loads((HISTORICAL / "case.json").read_text())
    assert target.case == original_case, "Original case differs"
    original = json.loads((HISTORICAL / "observation_manifest.json").read_text())
    assert target.runner.executable_hash == original["executable_sha256"]
    assert target.runner.adapter_hash == original["adapter_sha256"]
    assert target.runner.templates == original["templates_sha256"]
    assert target.space.d == 12
    return target


class DefensiveMixture:
    def __init__(self, models, weights):
        self.models = models
        self.weights = np.asarray(weights, float)
        assert np.all(self.weights > 0)
        np.testing.assert_allclose(self.weights.sum(), 1.0)

    def sample(self, size, rng):
        component = rng.choice(len(self.models), size, p=self.weights)
        z = np.empty((size, 12))
        for index, model in enumerate(self.models):
            rows = component == index
            if rows.any():
                z[rows] = model.sample(rows.sum(), rng)
        return z

    def logpdf(self, z):
        return logsumexp([np.log(prob) + model.logpdf(z)
                          for prob, model in zip(self.weights, self.models)], axis=0)


class Uniform:
    def sample(self, size, rng):
        return rng.random((size, 12))

    def logpdf(self, z):
        return np.where(np.all((z >= 0) & (z <= 1), axis=1), 0.0, -np.inf)


def old_reference():
    with np.load(HISTORICAL / "reference/frozen/reference_population.npz") as data:
        finite = np.isfinite(data["logp"])
        return {key: data[key][finite] for key in ("z", "logp", "logq", "weights")}


def train_baseline(path):
    data = old_reference()
    z, lp, lq = data["z"], data["logp"], data["logq"]
    state = logit(z)
    log_weight = lp - lq
    raw_logw = log_weight.copy()
    log_weight = np.minimum(log_weight, np.sort(log_weight)[-100])
    weights = np.exp(log_weight - logsumexp(log_weight))
    fit = weighted_summary(state, weights)
    cov = fit["covariance"] + .035 * np.eye(12)
    params = LogitStudentMixture([.67,.33], [fit["mean"],fit["mean"]], [cov * .75,cov * 1.8], df=9,
                                  uniform_weight=.04)
    save_json(path, params.serialise())
    save_json(path.with_suffix(".training.json"), {"role":"discarded native pilot baseline",
        "data": str(HISTORICAL / "reference/frozen/reference_population.npz"),
        "finite_archived_rows": len(z),
        "clipped_highest_importance_ratios": 99, "training_only": True,
        "max_archived_log_weight": raw_logw.max()})


def model_for(path):
    path = Path(path).resolve()
    if path.suffix == ".npz":
        from train_flow import FlowProposal
        return FlowProposal.from_file(path)
    spec = json.loads(path.read_text())
    if spec["kind"] == "guarded_flow_mixture":
        components = []
        for source in spec["components"]:
            if source["kind"] == "unit_uniform":
                components.append(Uniform())
                continue
            model = path.parent / source["file"]
            assert digest(model) == source["sha256"]
            components.append(model_for(model))
        return DefensiveMixture(components, [part["weight"] for part in spec["components"]])
    return proposal_from(path)


def run_batch(target, proposal, file, seed, size, workers):
    rng = np.random.default_rng(seed)
    intended = proposal.sample(size, rng)
    logq = np.asarray(proposal.logpdf(intended))
    assert np.all(np.isfinite(logq[np.all((intended >= 0) & (intended <= 1), axis=1)]))
    # Out-of-support numerical atoms have zero target mass and enter only N.
    logq = np.where(np.all(intended == -1, axis=1), 0.0, logq)
    partial_file = file.with_name(file.stem + ".partial.npz")
    size_fit = len(target.obs.values)
    if partial_file.exists():
        with np.load(partial_file) as stored:
            np.testing.assert_array_equal(stored["z"], intended)
            np.testing.assert_array_equal(stored["logq"], logq)
            lp, vectors, finished = stored["logp"], stored["vectors"], stored["finished"]
    else:
        lp, vectors, finished = np.full(size, np.nan), np.full((size, size_fit), np.nan), np.zeros(size, dtype=bool)

    def one(z):
        native_lp = target.exact(z)
        response = target.predict(z)[0] if np.isfinite(native_lp) else np.full(size_fit, np.nan)
        return native_lp, response

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = np.flatnonzero(~finished)
        for offset in range(0, len(pending), 24):
            chunk = pending[offset:offset+24]
            event0, request0, selection0 = len(target.runner.events), len(target.requests), len(target.runner.selections)
            result = list(pool.map(one, intended[chunk]))
            lp[chunk], vectors[chunk] = [v[0] for v in result], [v[1] for v in result]
            finished[chunk] = True
            # The native caches are immutable and can recover work interrupted before this checkpoint.
            ledger = file.parent / "native_ledger.jsonl"
            with ledger.open("a") as stream:
                trace = {"batch":file.stem, "row_ids":chunk,
                         "native_attempts":target.runner.events[event0:],
                         "requests":target.requests[request0:],
                         "selections":target.runner.selections[selection0:]}
                stream.write(json.dumps(json_safe(trace), separators=(",",":")) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            target.runner.events.clear()
            target.requests.clear()
            target.runner.selections.clear()
            target._pred.clear()
            target._logs.clear()
            save_arrays(partial_file, z=intended, logp=lp, logq=logq, vectors=vectors, finished=finished)
            if finished.sum() % 96 == 0 or finished.all():
                print(f"{file.stem}: {finished.sum()}/{size}; valid {np.isfinite(lp).sum()}; "
                      f"{time.monotonic()-started:.1f} sec this launch", flush=True)
    assert finished.all()
    partial_file.replace(file)


def diagnostics(batches):
    z, lp, lq = (np.concatenate([row[key] for row in batches]) for key in ("z", "logp", "logq"))
    w, ess, lz = importance_weights(lp, lq)
    summary = weighted_summary(z, w)
    data = {"status":"extending", "n":len(z), "ess":ess, "logZ":lz, "weighted_summary":summary,
            "maximum_weight":w.max(), "valid_native_rows":np.isfinite(lp).sum(),
            "batch_ESS":[importance_weights(a["logp"],a["logq"])[1] for a in batches]}
    if len(batches) >= 2:
        cut = sum(len(a["z"]) for a in batches[:len(batches)//2])
        halves = (slice(None,cut), slice(cut,None))
        part = [importance_weights(lp[s],lq[s]) for s in halves]
        summaries = [weighted_summary(z[s],p[0]) for s,p in zip(halves,part)]
        sd = np.sqrt(np.maximum(np.diag(summary["covariance"]), 1e-14))
        delta = np.max(abs(summaries[0]["mean"] - summaries[1]["mean"])/sd)
        dz = abs(part[0][2]-part[1][2])
        half_ess = [p[1] for p in part]
        stable = ess >= 400 and min(half_ess) >= 400/3 and delta < .2 and dz < .2
        data.update(status="complete" if stable else "extending",
                    independent_half_ess=half_ess, independent_half_mean_discrepancy_sigma=delta,
                    independent_half_logZ_difference=dz,
                    independent_half_covariance_standardised_frobenius=
                      np.linalg.norm((summaries[0]["covariance"]-summaries[1]["covariance"])/sd[:,None]/sd[None,:],"fro"),
                    independent_half_quantile_standardised=abs(summaries[0]["quantiles"]-summaries[1]["quantiles"])/sd)
    data["logZ_MCSE_delta"] = np.sqrt(max((len(w)*(w@w)-1)/(len(w)-1),0.))
    return data, z, lp, lq, w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("baseline","reference"))
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--run-name", default="reference")
    parser.add_argument("--workers", type=int, choices=range(1,5), default=4)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=2026112219)
    parser.add_argument("--batches", type=int, default=32)
    args = parser.parse_args()
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name)
    if args.stage == "baseline":
        args.proposal = HERE / "baseline.json"
        args.run_name = "development_baseline"
        args.size, args.batches = 384, 1
        seed = 2026112005
        if not args.proposal.exists():
            train_baseline(args.proposal)
    else:
        assert args.proposal
        seed = args.seed
    where = HERE / args.run_name
    where.mkdir(exist_ok=True)
    with (where / "process.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(where, args, seed)


def run(where, args, seed):
    target = target_for(where)
    proposal = model_for(args.proposal)
    target.phase = args.stage
    metadata = {"stage": args.stage, "proposal_path": str(args.proposal.resolve()),
                "proposal_sha256": digest(args.proposal), "seed": seed, "seed_batch_stride":104729,
                "batch_size":args.size, "observation_sha256":digest(OBSERVATION),
                "native_hierarchy":target.runner.protocol,
                "prior":"original 12-dimensional admissible affine unit box",
                "acceptance":{"ESS":400,"each_half_ESS":400/3,"max_standardized_half_mean_difference":.2,"max_half_logZ_difference":.2}}
    if args.stage == "reference":
        metadata["engine_sha256"] = {name:digest(HERE/name) for name in
                                     ("run_reference.py","train_flow.py","export_reference.py")}
        metadata["discarded_proposal_history_excluded"] = True
    protocol = where/"protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_text()) == json_safe(metadata)
    else:
        save_json(protocol, metadata)
    print(f"Validated paired noise, exact target and native hierarchy. Starting {args.stage} at {where}.", flush=True)
    batches = []
    for batch in range(args.batches):
        file = where / f"batch_{batch+1:03d}.npz"
        if not file.exists():
            run_batch(target, proposal, file, seed+104729*batch, args.size, args.workers)
        with np.load(file) as data:
            batches.append(dict(data))
        summary, z, lp, lq, w = diagnostics(batches)
        summary["statistical_role"] = "discarded proposal development" if args.stage=="baseline" else "prospective frozen-proposal reference"
        save_json(where/"reference_summary.json", summary)
        print({key:summary[key] for key in ("status","n","ess","logZ","maximum_weight")}, flush=True)
        if summary["status"] == "complete" and args.stage == "reference":
            save_arrays(where/"reference_population.npz", z=z, logp=lp, logq=lq, weights=w)
            from export_reference import export
            export(where, target, batches, z, lp, w, summary, args.workers)
            break


if __name__ == "__main__":
    main()
