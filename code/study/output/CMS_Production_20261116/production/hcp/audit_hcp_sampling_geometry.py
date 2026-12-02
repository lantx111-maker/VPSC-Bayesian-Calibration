"""Read-only proposal/acceptance geometry diagnosis; no native evaluations."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from scipy.special import ndtr
from production_hcp import proposal_from
from production_common import marginal_screen, weighted_summary
from vpsc_opt.campaign import ActiveProblem
from vpsc_opt.gp import BlockGP
from vpsc_opt.likelihood import GaussianObservation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def problem_for(noise):
    case = json.loads((HERE / 'config.json').read_text())['case']
    obs = np.load(HERE / f'observations_{noise}.npz')
    gps = {}
    for task in (t for t in case['tasks'] if t['role'] == 'calibration'):
        a = np.load(HERE / 'full' / str(noise) / 'training/conditional_17' / f'query_48_{task["name"]}_gp.npz')
        gps[task['name']] = BlockGP(length_scale=a['length_scale'], nugget=float(a['nugget'])).fit(
            a['x'], a['y'], output_cov=a['output_covariance'], optimise=False)
    blocks = json.loads((HERE / 'observation_blocks.json').read_text())
    return ActiveProblem(case, GaussianObservation(obs['values'], obs['covariance']), gps,
        {key: slice(v['start'], v['stop']) for key, v in blocks.items()})


def chain_snapshot(directory):
    for _ in range(10):
        raw = (directory / 'sampling_summary.json').read_bytes()
        summary = json.loads(raw)
        try:
            a = np.load(directory / 'chains.npz')
            z, lp = a['unit_chains'], a['log_density']
        except (OSError, ValueError):
            time.sleep(.2)
            continue
        if z.shape[1] == summary['steps_per_chain'] and (directory / 'sampling_summary.json').read_bytes() == raw:
            return summary, z, lp
        time.sleep(.2)
    raise RuntimeError('Sampling checkpoint changed repeatedly during read-only snapshot')


def movement_audit(noise, mode, proposal, vectors, problem):
    directory = HERE / 'full' / str(noise) / 'sampling' / f'conditional_17_{mode}_marginal'
    if not (directory / 'sampling_summary.json').exists():
        return {'noise': noise, 'mode': mode, 'status': 'awaiting first completed chunk'}
    summary, chains, logs = chain_snapshot(directory)
    buckets = {name: {'attempts': 0, 'prior_valid': 0, 'stage1_passed': 0, 'accepted': 0,
        'accepted_unit_squared_travel': 0., 'accepted_feature_squared_travel': 0.,
        'accepted_eigendirection_squared_travel': np.zeros(12), 'native_screen_differences': []}
        for name in ('independence', 'feature_full_RW')}
    n = chains.shape[1]
    for chain in range(4):
        current_screen = marginal_screen(problem, np.asarray(summary['initial_states'][chain])) if mode == 'da' else 0.
        for extension in range(n // 600):
            trace = np.load(directory / f'proposal_trace_chain_{chain+1}_extension_{extension+1:02d}.npz')
            start = extension * 600
            previous = np.vstack([np.asarray(summary['initial_states'][chain]) if start == 0 else chains[chain, start-1], chains[chain, start:start+599]])
            before = proposal.transform(previous)
            candidate = trace['proposed_z']
            valid = np.all((candidate >= 0) & (candidate <= 1), axis=1)
            transformed = np.full_like(candidate, np.nan)
            transformed[valid] = proposal.transform(candidate[valid])
            difference = transformed - before
            moved = chains[chain, start:start+600] - previous
            for i in range(600):
                name = 'independence' if trace['component'][i] == 0 else 'feature_full_RW'
                bucket = buckets[name]
                passed, accepted = bool(trace['stage1_passed'][i]), bool(trace['accepted'][i])
                bucket['attempts'] += 1
                bucket['prior_valid'] += bool(valid[i])
                bucket['stage1_passed'] += passed
                bucket['accepted'] += accepted
                if accepted:
                    bucket['accepted_unit_squared_travel'] += float(moved[i] @ moved[i])
                    bucket['accepted_feature_squared_travel'] += float(difference[i] @ difference[i])
                    bucket['accepted_eigendirection_squared_travel'] += (difference[i] @ vectors) ** 2
                global_index = start + i
                if mode == 'da' and passed and valid[i] and global_index > 0 and np.isfinite(trace['proposed_logp'][i]):
                    native_difference = float(trace['proposed_logp'][i] - logs[chain, global_index-1])
                    screen_difference = float(trace['proposed_screen'][i] - current_screen)
                    bucket['native_screen_differences'].append([native_difference, screen_difference])
                if accepted and mode == 'da':
                    current_screen = float(trace['proposed_screen'][i])
    for bucket in buckets.values():
        count = bucket['attempts']
        bucket['acceptance_fraction'] = bucket['accepted'] / count
        bucket['prior_valid_fraction'] = bucket['prior_valid'] / count
        bucket['stage1_fraction'] = bucket['stage1_passed'] / count
        bucket['unit_ESJD_per_component_attempt'] = bucket['accepted_unit_squared_travel'] / count
        bucket['feature_ESJD_per_component_attempt'] = bucket['accepted_feature_squared_travel'] / count
        bucket['eigendirection_ESJD_per_component_attempt'] = (bucket.pop('accepted_eigendirection_squared_travel') / count).tolist()
        delta = np.asarray(bucket.pop('native_screen_differences'))
        if len(delta):
            bucket['stage1_passed_native_evaluated_subset'] = {'n': len(delta),
                'delta_native_quantiles': np.quantile(delta[:, 0], [.05, .5, .95]).tolist(),
                'delta_screen_quantiles': np.quantile(delta[:, 1], [.05, .5, .95]).tolist(),
                'native_screen_delta_correlation': float(np.corrcoef(delta.T)[0, 1]),
                'sign_disagreement_fraction': float(np.mean(np.sign(delta[:, 0]) != np.sign(delta[:, 1]))),
                'screen_minus_native_delta_SD': float(np.std(delta[:, 1] - delta[:, 0], ddof=1)),
                'selection_scope': 'Original likelihood available only after stage1; this conditional subset does not identify unexecuted native outcomes.'}
    return {'noise': noise, 'mode': mode, 'steps_per_chain': n,
        'Rhat': summary['diagnostics']['rhat_max'], 'ESS': summary['diagnostics']['ess_min'],
        'branches': buckets, 'source_summary_sha256': digest(directory / 'sampling_summary.json')}


def main():
    records = []
    for noise in (20261116, 20261117):
        warmup = HERE / 'full' / str(noise) / 'inference_warmup'
        proposal = proposal_from(warmup / 'frozen_inference_proposal.json')
        covariance = np.load(warmup / 'frozen_RW_covariances.npz')['feature']
        eigenvalues, vectors = np.linalg.eigh(covariance)
        native = np.load(warmup / 'native_covariance_repair_v3.npz')
        problem = problem_for(noise)
        fits = []
        rng = np.random.default_rng(821711 + noise)
        standard = rng.normal(size=(65536, 12))
        root = vectors @ np.diag(np.sqrt(eigenvalues))
        for fitted, A in zip(native['fitted_states'], native['native_jacobians']):
            transformation = proposal.transformation_jacobian(fitted)
            sensitivity = A @ np.linalg.inv(transformation)
            information = sensitivity.T @ sensitivity
            in_basis = vectors.T @ information @ vectors
            directional_variance = eigenvalues * np.diag(in_basis)
            precision_scaled = root.T @ information @ root
            squared = np.einsum('ni,ij,nj->n', standard, precision_scaled, standard)
            full_acceptance = float(np.mean(2 * ndtr(-.5 * np.sqrt(np.maximum(squared, 0)))))
            direction_acceptance = float(np.mean(2 / np.pi * np.arctan(2 / np.sqrt(np.maximum(directional_variance, 1e-30)))))
            feature = proposal.transform(fitted)[0]
            screen0 = marginal_screen(problem, fitted)
            screen_curvatures = []
            for j in range(12):
                direction = vectors[:, j]
                distance = np.minimum(feature, 1 - feature) / np.maximum(abs(direction), 1e-30)
                step = min(.001, .3 * np.sqrt(eigenvalues[j]), .45 * float(distance.min()))
                if step < 1e-7:
                    screen_curvatures.append(None)
                    continue
                low, high = proposal.inverse(feature - step * direction)[0], proposal.inverse(feature + step * direction)[0]
                assert np.all((low >= 0) & (low <= 1)) and np.all((high >= 0) & (high <= 1))
                curvature = -(marginal_screen(problem, low) - 2 * screen0 + marginal_screen(problem, high)) / step**2
                screen_curvatures.append(float(curvature))
            fits.append({'own_fit_unit_state': fitted.tolist(),
                'expected_native_Gauss_Newton_squared_response_jump_full_RW': float(np.trace(precision_scaled)),
                'native_Gauss_Newton_squared_response_jump_by_RW_eigendirection': directional_variance.tolist(),
                'native_Gauss_Newton_curvature_by_RW_eigendirection': np.diag(in_basis).tolist(),
                'screen_predictive_logdensity_negative_second_derivative_by_eigendirection': screen_curvatures,
                'native_precision_scaled_RW_eigenvalues': np.linalg.eigvalsh(precision_scaled).tolist(),
                'unbounded_local_Gaussian_full_RW_acceptance_proxy': full_acceptance,
                'unbounded_local_Gaussian_single_same_scale_eigendirection_acceptance_proxy': direction_acceptance,
                'proxy_scope': 'Own native-fit finite-difference Gauss-Newton geometry; omits box boundaries, nonlinear history effects and DA filtering.'})
        # Reference covariance is diagnostic only. It is never returned to any
        # proposal-construction or native-sampling controller.
        reference = np.load(HERE / 'full' / str(noise) / 'reference/frozen/reference_population.npz')
        positive = reference['weights'] > 0
        reference_feature = proposal.transform(reference['z'][positive]) @ vectors
        summary = weighted_summary(reference_feature, reference['weights'][positive])
        reference_sd = np.sqrt(np.diag(summary['covariance']))
        records.append({'noise': noise, 'frozen_feature_coordinate_proposal_SD': np.sqrt(np.diag(covariance)).tolist(),
            'frozen_RW_covariance_eigenvalues': eigenvalues.tolist(), 'frozen_RW_eigenvectors_columns': vectors.tolist(),
            'own_native_fit_diagnostics': fits,
            'posthoc_ONLY_native_reference_feature_SD_in_frozen_basis': reference_sd.tolist(),
            'posthoc_ONLY_proposal_SD_over_reference_SD': (np.sqrt(eigenvalues) / reference_sd).tolist(),
            'reference_quantities_are_not_proposal_inputs': True,
            'movement': [movement_audit(noise, mode, proposal, vectors, problem) for mode in ('da', 'mh')],
            'source_sha256': {'frozen_proposal': digest(warmup / 'frozen_inference_proposal.json'),
                'frozen_RW_covariance': digest(warmup / 'frozen_RW_covariances.npz'),
                'own_native_fit_Jacobians': digest(warmup / 'native_covariance_repair_v3.npz')}})
    result = {'native_calls': 0, 'campaign_or_sampling_inputs_modified': False, 'records': records,
        'technical_balance_assessment': 'A state-independently chosen fixed eigendirection/block Gaussian step is symmetric in feature coordinates. Its conditional target is pi_z(z)/|J_T(z)|, so the full log|J_T(current)|-log|J_T(candidate)| enters stage1 even for a rank-one step. Reject outside-box proposals; do not clip or use unaccounted truncated proposals. Each component and their fixed mixture preserve the same original target. Screen tempering L_s**beta preserves the same corrected target when the matching tempered screen is used at both stages.',
        'native_reference_use': 'Posthoc diagnosis only, never proposal/kernel construction.',
        'source_script_sha256': digest(__file__)}
    (HERE / 'sampling_geometry_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for record in records:
        print('noise', record['noise'], 'nativeGNfullRWjump', [round(f['expected_native_Gauss_Newton_squared_response_jump_full_RW'], 3) for f in record['own_native_fit_diagnostics']],
              'GaussianproxyacceptFull', [round(f['unbounded_local_Gaussian_full_RW_acceptance_proxy'], 5) for f in record['own_native_fit_diagnostics']],
              'single', [round(f['unbounded_local_Gaussian_single_same_scale_eigendirection_acceptance_proxy'], 5) for f in record['own_native_fit_diagnostics']])
        for movement in record['movement']:
            if 'branches' in movement:
                print(movement['mode'], movement['steps_per_chain'], {name: {k: b[k] for k in ['acceptance_fraction', 'prior_valid_fraction', 'unit_ESJD_per_component_attempt']} for name, b in movement['branches'].items()})


if __name__ == '__main__':
    main()
