"""Reference-only mode refinement after quantified kappa20 proposal failure."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from scipy.optimize import least_squares
from hcp_inference import load_target
from hcp_feature_proposal import VoceFeatureMixture, adapt_features
from production_hcp import proposal_from, save_events
from production_common import importance_reference, importance_weights, weighted_summary, save_json
from refine_hcp_deployment import mixture_from_own_states
from vpsc_opt.likelihood import GaussianObservation
from export_hcp import csv_file


def local_native_mode(target, start, directory, workers=2):
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / 'native_mode_and_covariance.npz'
    if saved.exists():
        a = np.load(saved)
        return a['mode'], a['unit_covariance']
    step = .012
    evaluations = []

    def jacobian(z):
        shifts, denominators = [], []
        for j in range(12):
            lower, upper = z.copy(), z.copy()
            lower[j], upper[j] = max(1e-6, z[j] - step), min(1 - 1e-6, z[j] + step)
            shifts.extend([lower, upper])
            denominators.append(upper[j] - lower[j])
        with ThreadPoolExecutor(workers) as pool:
            residual = list(pool.map(target.residual, shifts))
        return np.column_stack([(residual[2*j+1] - residual[2*j]) / denominators[j] for j in range(12)])

    def residual(z):
        value = target.residual(z)
        evaluations.append({'z': z.copy(), 'squared_whitened_residual': float(value @ value)})
        save_json(directory / 'native_fit_progress.json', evaluations)
        return value

    fit = least_squares(residual, np.clip(start, 1e-5, 1 - 1e-5), jac=jacobian,
        bounds=(np.full(12, 1e-5), np.full(12, 1 - 1e-5)), max_nfev=20,
        ftol=1e-4, xtol=8e-4, gtol=5e-3)
    mode = np.clip(fit.x, .002, .998)
    jac = jacobian(mode)
    eig, basis = np.linalg.eigh(jac.T @ jac)
    covariance = (basis * (1 / np.maximum(eig, 8.))[None, :]) @ basis.T
    np.savez_compressed(saved, mode=mode, native_whitened_jacobian=jac, unit_covariance=covariance)
    save_json(directory / 'native_fit_summary.json', {'initial_state': start, 'mode': mode,
        'native_loglike': target.exact(mode), 'nfev': fit.nfev, 'njev': fit.njev,
        'least_squares_success': bool(fit.success), 'native_jacobian_unit_step': step,
        'native_jacobian_singular_values': np.linalg.svd(jac, compute_uv=False),
        'proposal_precision_floor': 8., 'role': 'reference-proposal construction only',
        'generating_parameters_or_deployment_sampler_state_used': False})
    print('mismatch reference-only mode logL', target.exact(mode), 'nfev', fit.nfev, flush=True)
    return mode, covariance


def posterior_exports(target, reference, where, workers=2):
    z, weights = reference['z'], reference['weights']
    vectors = np.full((len(z), 132), np.nan)
    for i, state in enumerate(z):
        if target.space.valid(state):
            vectors[i] = target.predict(state)[0]
    np.savez_compressed(where / 'reference/frozen/native_calibration_vectors.npz', z=z,
        full_native_vectors=vectors, valid=np.isfinite(reference['logp']))
    summary = weighted_summary(target.space.physical(z) * 20., weights)
    truth = np.asarray(target.case['truth']) * 20.
    csv_file(HERE / 'fixed_model_mismatch_physical_parameters.csv', [
        {'parameter': name, 'unit': 'MPa', 'mean': summary['mean'][j], 'SD': np.sqrt(summary['covariance'][j, j]),
         'q025': summary['quantiles'][0, j], 'q975': summary['quantiles'][2, j],
         'prescribed_physical_input': truth[j], 'input_within95': bool(summary['quantiles'][0, j] <= truth[j] <= summary['quantiles'][2, j]),
         'qualified_reference_ESS': reference['summary']['ess'], 'scope': 'Single fixed-original-model kappa20 mismatch posterior with the same observation-noise draw.'}
        for j, name in enumerate(target.space.names)])
    rng = np.random.default_rng(20261116 + 882411)
    ids = rng.choice(len(z), 256, p=weights)
    unique, inverse = np.unique(z[ids], axis=0, return_inverse=True)
    task = next(t for t in target.case['tasks'] if t['role'] == 'prediction')
    with ThreadPoolExecutor(workers) as pool:
        response = np.asarray(list(pool.map(lambda state: target.evaluate(target.space.physical(state), task)['vector'], unique)))
    draws = response[inverse]
    scale = np.r_[np.full(21, 20.), np.ones(12)]
    displayed = draws * scale
    quantiles = np.quantile(displayed, [.025, .5, .975], axis=0)
    np.savez_compressed(where / 'heldout_latent_predictive.npz', reference_indices=ids, unique_states=unique,
        unique_native_response=response, inverse=inverse, full_native_draws=draws, display_scale=scale,
        mean=displayed.mean(axis=0), quantiles=quantiles)
    truth_response = np.load(HERE / 'resolution/20261116/mismatch_observations_texture_kappa20.npz')['heldout'] * scale
    grid = np.linspace(target.case['strain_min'], target.case['strain_end'], 21)
    records = []
    for j in range(33):
        observable = 'stress_MPa' if j < 21 else ['P2_cz', 'P4_cz', 'cx2_minus_cy2'][(j - 21) % 3] if j < 30 else 'PTR_EFFR4'
        strain = grid[j] if j < 21 else target.case['texture_strains'][(j - 21) // 3] if j < 30 else target.case['texture_strains'][j - 30]
        records.append({'variant_truth': 'texture_kappa20', 'fixed_model_texture_kappa': 25,
            'task': task['name'], 'observable': observable, 'strain': strain,
            'mean': displayed[:, j].mean(), 'q025': quantiles[0, j], 'q975': quantiles[2, j],
            'mean_conditional_resampling_MCSE': displayed[:, j].std(ddof=1) / 16.,
            'alternate_generating_response': truth_response[j], 'native_reference_ESS': reference['summary']['ess'],
            'posterior_draws': 256, 'scope': 'Latent fixed-model prediction under the independently qualified mismatch posterior.'})
    csv_file(HERE / 'fixed_model_mismatch_heldout_curves.csv', records)
    error = displayed[:, :21].mean(axis=0) - truth_response[:21]
    save_json(where / 'predictive_summary.json', {'posterior_draws': 256, 'unique_states': len(unique),
        'native_reference_ESS': reference['summary']['ess'], 'heldout_mean_stress_RMSE_MPa': np.sqrt(np.mean(error**2)),
        'heldout_mean_stress_max_error_MPa': np.max(abs(error)),
        'interval_scope': 'pointwise latent95%; resampling MCSE conditional on the accepted native reference',
        'paired_noise_verified': True})


def main():
    where = HERE / 'mismatch/texture_kappa20'
    frozen = where / 'reference/frozen'
    archive = where / 'reference/development_frozen_v1_N3072'
    if not archive.exists():
        old = json.loads((frozen / 'reference_summary.json').read_text())
        assert old['status'] != 'complete' and old['ess'] < 400
        frozen.rename(archive)
    batches = [np.load(path) for path in sorted(archive.glob('batch_*.npz'))]
    old_z, old_lp, old_lq = [np.concatenate([a[k] for a in batches]) for k in ('z', 'logp', 'logq')]
    weights, ess, logz = importance_weights(old_lp, old_lq)
    index = int(np.argmax(weights))
    observed = np.load(HERE / 'resolution/20261116/mismatch_observations_texture_kappa20.npz')
    nominal = np.load(HERE / 'observations_20261116.npz')
    np.testing.assert_allclose(observed['values'] - observed['generating'], nominal['values'] - nominal['generating'], rtol=0, atol=2e-14)
    target = load_target()
    target.obs = GaussianObservation(observed['values'], observed['covariance'])
    target.L = np.linalg.cholesky(target.obs.covariance)
    target.generating_responses = observed['generating']
    target._logs = {}
    target.save_observation(where)
    target.phase = 'reference_only_kappa20_native_mode_refinement'
    start, cpu = time.perf_counter(), time.process_time()
    directory = where / 'reference/mode_refinement_v2'
    directory.mkdir(parents=True, exist_ok=True)
    try:
        final = directory / 'known_final_proposal.json'
        if (frozen / 'frozen_reference_proposal.json').exists():
            proposal = proposal_from(frozen / 'frozen_reference_proposal.json')
        elif final.exists():
            proposal = proposal_from(final)
        else:
            mode, covariance = local_native_mode(target, old_z[index], directory / 'native_mode', workers=2)
            old_proposal = proposal_from(archive / 'frozen_reference_proposal.json')
            transform = old_proposal.transformation_jacobian(mode)
            feature_cov = transform @ covariance @ transform.T + np.eye(12) * 1e-8
            centre = old_proposal.transform(mode)[0]
            proposal = VoceFeatureMixture(old_proposal.lower.ravel(), old_proposal.upper.ravel(), old_proposal.theta1,
                np.r_[.65 * np.array([.75, .25]), .35 * old_proposal.weights],
                np.vstack([centre, centre, old_proposal.means]),
                np.concatenate([(feature_cov * 1.5)[None], (feature_cov * 4.)[None], old_proposal.covariances]),
                gamma=.15, df=7, uniform_weight=.05)
            save_json(directory / 'initial_known_proposal.json', proposal.serialise())
            proposal, records = adapt_features(target, proposal, directory / 'populations',
                seed=20261116 + 891723, populations=3, population_size=1024, workers=2, purpose='reference')
            last = np.load(directory / 'populations/adaptive_03.npz')
            weight, last_ess, last_logz = importance_weights(last['logp'], last['logq'])
            if last_ess >= 35:
                proposal = mixture_from_own_states(proposal, last['z'], weight, retained_weight=.35, clusters=6)
            save_json(final, proposal.serialise())
            save_json(directory / 'provenance.json', {'role': 'reference-only mode/proposal refinement; no deployment inputs changed',
                'discarded_old_stream': str(archive), 'old_draws': len(old_z), 'old_ESS': ess, 'old_logZ': logz,
                'old_maximum_weight': weights[index], 'native_fit_initial': old_z[index],
                'native_fit_initial_loglike': old_lp[index], 'initial_selected_from': 'highest known importance weight among completed old native batches',
                'native_workers': 2, 'uniform_original_prior_support_probability': .05,
                'last_training_population_ESS': last_ess,
                'extra_weighted_GMM_applied_only_if_training_ESS_at_least': 35,
                'new_final_batches_independent_of_all_mode_and_adaptation_data': True,
                'retained_DA_MH_proposal_covariance_or_observations_changed': False,
                'same_noise_draw_as_nominal_verified': True})
        reference = importance_reference(target, proposal, frozen, seed=20261116 + 1782291,
            batch_size=1024, min_ess=400, batches=2, workers=2, max_batches=512)
        posterior_exports(target, reference, where, workers=2)
        save_json(where / 'MISMATCH_REFERENCE_COMPLETE.json', {'qualified': True, 'ESS': reference['summary']['ess'],
            'mode_refinement_role': 'reference only', 'all12original_coefficients_free': True,
            'new_observations_or_likelihood_invented': False, 'same_nominal_noise_draw': True})
    finally:
        phase = 1
        while (directory / f'execution_phase_{phase:02d}_events.json.gz').exists():
            phase += 1
        save_events(target, directory / f'execution_phase_{phase:02d}_events.json.gz')
        save_json(directory / f'execution_phase_{phase:02d}_cost.json', {'cost': target.cost_snapshot(),
            'python_cpu_seconds': time.process_time() - cpu, 'wall_seconds': time.perf_counter() - start,
            'native_workers': 2, 'role': 'reference-only mismatch precision; excluded from deployment acceleration'})


if __name__ == '__main__':
    main()
