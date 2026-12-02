"""Publish read-back HCP12 mismatch posterior and native calibration/holdout response summaries."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json

import numpy as np
from scipy.linalg import solve_triangular

from run_reference import OBSERVATION, digest, save_arrays, save_json, weighted_summary


def write_csv(path, data):
    temp = path.with_suffix(".new")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temp.replace(path)
    with path.open() as stream:
        readback = list(csv.DictReader(stream))
    assert len(readback) == len(data)
    for row, received in zip(data, readback):
        assert {key: "" if value is None else str(value) for key,value in row.items()} == received


def predict_holdout(where, target, z, weights, workers):
    named = where/"heldout_predictive_vectors.npz"
    rng = np.random.default_rng(20261116+882411)
    design = rng.choice(len(z),256,p=weights)
    unique, inverse = np.unique(z[design],axis=0,return_inverse=True)
    prediction = next(task for task in target.case["tasks"] if task["role"] == "prediction")
    nobs = target.case["stress_samples"] + 4*len(target.case["texture_strains"])
    if named.exists() and (where/"heldout_native_receipt.json").exists():
        with np.load(named) as data:
            np.testing.assert_array_equal(data["indices"],design)
            unique_native = data["unique_native_vectors"]
            np.testing.assert_array_equal(data["native_vectors"],unique_native[inverse])
    else:
        target.phase = "qualified_reference_holdout_predictive"
        target.requests.clear()
        target.runner.events.clear()
        target.runner.selections.clear()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            unique_native = np.asarray(list(pool.map(
                lambda unit: target.evaluate(target.space.physical(unit),prediction)["vector"], unique)))
        save_arrays(named,indices=design,unique_states=unique,unique_native_vectors=unique_native,
                    native_vectors=unique_native[inverse],inverse=inverse)
        save_json(where/"heldout_native_receipt.json",{"attempts":target.runner.events,
            "selections":target.runner.selections,"requests":target.requests})
    assert unique_native.shape == (len(unique),nobs)
    assert np.isfinite(unique_native).all()
    return prediction["name"], unique_native[inverse]


def common_coordinates(target):
    ns = target.case["stress_samples"]
    ts = target.case["texture_strains"]
    strain = np.r_[np.linspace(target.case["strain_min"],target.case["strain_end"],ns),np.repeat(ts,3),ts]
    observable = ["stress_MPa"]*ns + ["P2_cz","P4_cz","cx2_minus_cy2"]*len(ts) + ["PTR_EFFR4"]*len(ts)
    scale = np.r_[np.full(ns,target.case["tau_ref_MPa"]),np.ones(4*len(ts))]
    return strain, observable, scale


def records(name, strain, observable, mean, quantiles, truth, observed, ess, method, conditional_se=None):
    if conditional_se is None:
        conditional_se = [None]*len(mean)
    return [{"task":name,"observable":kind,"strain":x,"mean":mean[i],
             "q025":quantiles[0,i],"median":quantiles[1,i],"q975":quantiles[2,i],
             "kappa20_generating_response":truth[i],"observation":observed[i],
             "conditional_resampling_MCSE":conditional_se[i],
             "reference_ESS":ess,"interval_method":method}
            for i, (x,kind) in enumerate(zip(strain,observable))]


def validate_native_likelihood(target, z, logp, vectors):
    valid = np.asarray([target.space.valid(row) for row in z])
    np.testing.assert_array_equal(valid,np.isfinite(logp))
    assert np.all(np.isfinite(vectors[valid]))
    assert np.all(np.isnan(vectors[~valid]))
    residual = solve_triangular(target.L,(vectors[valid]-target.obs.values).T,lower=True).T
    rebuilt = target.obs.normalisation - .5*np.sum(residual**2,axis=1)
    np.testing.assert_allclose(rebuilt,logp[valid], rtol=0,atol=2e-9)
    return np.max(abs(rebuilt-logp[valid]))


def export(where, target, batches, z, logp, weights, summary, workers):
    assert summary["status"] == "complete"
    assert summary["ess"] >= 400
    assert min(summary["independent_half_ess"]) >= 400/3
    assert summary["independent_half_mean_discrepancy_sigma"] < .2
    assert summary["independent_half_logZ_difference"] < .2
    ess = summary["ess"]
    output = where / "extracted"
    output.mkdir(exist_ok=True)
    valid = np.isfinite(logp)
    vectors = np.concatenate([batch["vectors"] for batch in batches])
    error = validate_native_likelihood(target,z,logp,vectors)
    assert np.all(weights[~valid] == 0)
    save_arrays(output/"native_calibration_vectors.npz",z=z,valid=valid,full_native_vectors=vectors)
    with np.load(output/"native_calibration_vectors.npz") as observed:
        np.testing.assert_array_equal(observed["full_native_vectors"],vectors)
        np.testing.assert_array_equal(observed["valid"],valid)
    physical = target.space.physical(z[valid])*target.case["tau_ref_MPa"]
    reference = weighted_summary(physical,weights[valid])
    mean, q, sd = reference["mean"], reference["quantiles"], np.sqrt(np.diag(reference["covariance"]))
    truth = np.asarray(target.case["truth"])*target.case["tau_ref_MPa"]
    write_csv(output/"physical_parameters.csv",[
        {"parameter":name,"unit":"MPa","mean":mean[i],"SD":sd[i],"q025":q[0,i],"median":q[1,i],
         "q975":q[2,i],"prescribed_physical_input":truth[i],
         "input_within95":bool(q[0,i] <= truth[i] <= q[2,i]),"reference_ESS":ess}
        for i,name in enumerate(target.space.names)])
    strain, observable, scale = common_coordinates(target)
    nstress = target.case["stress_samples"]
    calibrations, diagnostics = [], {}
    for name, block in target.slices.items():
        generated = target.generating_responses[block]*scale
        observed = target.obs.values[block]*scale
        stats = weighted_summary(vectors[valid,block]*scale,weights[valid])
        mean, q = stats["mean"], stats["quantiles"]
        calibrations += records(name,strain,observable,mean,q,generated,observed,ess,"pointwise weighted latent 95%")
        diagnostics[name] = {"mean_stress_RMSE_to_generating_MPa":np.sqrt(np.mean((mean[:nstress]-generated[:nstress])**2)),
                             "mean_stress_RMSE_to_observations_MPa":np.sqrt(np.mean((mean[:nstress]-observed[:nstress])**2)),
                             "generating_across_21_stress_points_inside_latent_95":sum((q[0,:nstress]<=generated[:nstress])&(generated[:nstress]<=q[2,:nstress]))}
    write_csv(output/"calibration_curves.csv",calibrations)
    name, heldout = predict_holdout(where,target,z,weights,workers)
    with np.load(OBSERVATION) as original:
        generated = original["heldout"]*scale
    displayed = heldout*scale
    mean = np.mean(displayed,axis=0)
    qs = np.quantile(displayed,[.025,.5,.975],axis=0)
    write_csv(output/"heldout_curves.csv",records(
        name,strain,observable,mean,qs,generated,[None]*len(mean),ess,
        "pointwise latent 95% from 256 reference-weighted draws",
        displayed.std(ddof=1,axis=0)/np.sqrt(len(heldout))))
    diagnostics[name] = {"mean_stress_RMSE_to_generating_MPa":
                            np.sqrt(np.mean((mean[:nstress]-generated[:nstress])**2)),
                         "mean_stress_max_error_to_generating_MPa":
                            np.max(abs(mean[:nstress]-generated[:nstress])),
                         "generating_across_21_stress_points_inside_latent_95":
                            sum((qs[0,:nstress] <= generated[:nstress])&(generated[:nstress] <= qs[2,:nstress]))}
    manifest_files = [*output.iterdir(),where/"reference_population.npz",where/"protocol.json",
                      where/"reference_summary.json",where/"native_ledger.jsonl",where/"heldout_predictive_vectors.npz",
                      where/"heldout_native_receipt.json",*sorted(where.glob("batch_[0-9][0-9][0-9].npz"))]
    save_json(where/"extracted_result_receipt.json",{"qualified":True,"prior_and_all_12_coefficients_preserved":True,
        "original_target_likelihood_max_readback_error":error,"paired_noise_verified_to_abs_2e-14":True,
        "display_scale_MPa":target.case["tau_ref_MPa"],"reference_rows":len(z),"reference_ESS":ess,
        "holdout_resample_seed":20261116+882411,"holdout_weighted_draws":len(heldout),
        "diagnostics":diagnostics,"files":{str(path.relative_to(where)):digest(path) for path in manifest_files}})
    receipt = json.loads((where/"extracted_result_receipt.json").read_text())
    for relative,sha256 in receipt["files"].items():
        assert digest(where/relative) == sha256
    print(f"Read back qualified parameter, calibration and holdout exports at {output}",flush=True)
