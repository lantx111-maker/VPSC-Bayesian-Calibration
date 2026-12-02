"""Posterior comparisons and native predictions after all four chains qualify."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from hcp_inference import load_target
from production_common import weighted_summary, save_json
from production_hcp import load_reference, save_events
from export_hcp import csv_file


def qualified_samplers():
    for noise in (20261116, 20261117):
        for mode in ('da', 'mh'):
            path = HERE / 'full' / str(noise) / 'sampling' / f'conditional_17_{mode}_marginal/sampling_summary.json'
            if not path.exists() or not json.loads(path.read_text())['diagnostics']['converged']:
                return False
    return True


def comparison(approximate, reference, normalisation_reference=None):
    sd = np.sqrt(np.diag((reference if normalisation_reference is None else normalisation_reference)['covariance']))
    error = (np.asarray(approximate['mean']) - reference['mean']) / sd
    covariance_error = (np.asarray(approximate['covariance']) - reference['covariance']) / sd[:, None] / sd[None, :]
    quantile_error = (np.asarray(approximate['quantiles']) - reference['quantiles']) / sd
    return {'max_abs_mean_standardised': float(np.max(abs(error))),
        'rms_mean_standardised': float(np.sqrt(np.mean(error**2))),
        'mean_standardised': error,
        'covariance_standardised_discrepancy': covariance_error,
        'quantile_standardised_discrepancy': quantile_error,
        'covariance_standardised_frobenius': float(np.linalg.norm(covariance_error, 'fro')),
        'quantile_standardised_max': float(np.max(abs(quantile_error)))}


def curve_rows(noise, method, native, generating, observed, case):
    rows = []
    scale = np.r_[np.full(21, 20.), np.ones(12)]
    for task_name, draws in native.items():
        values = draws * scale
        quantiles = np.quantile(values, [.025, .5, .975], axis=0)
        task = next(t for t in case['tasks'] if t['name'] == task_name)
        grid = np.linspace(case['strain_min'], case['strain_end'], 21)
        for j in range(33):
            observable = 'stress_MPa' if j < 21 else ['P2_cz', 'P4_cz', 'cx2_minus_cy2'][(j - 21) % 3] if j < 30 else 'PTR_EFFR4'
            strain = grid[j] if j < 21 else case['texture_strains'][(j - 21) // 3] if j < 30 else case['texture_strains'][j - 30]
            rows.append({'material': 'HCP12', 'noise_seed': noise, 'population': method,
                'task': task_name, 'role': task['role'], 'observable': observable, 'strain': strain,
                'mean': values[:, j].mean(), 'q025': quantiles[0, j], 'q975': quantiles[2, j],
                'mean_conditional_resampling_MCSE': values[:, j].std(ddof=1) / np.sqrt(len(values)),
                'generating_value': generating[task_name][j] * scale[j],
                'observed_value': observed[task_name][j] * scale[j] if task_name in observed else '',
                'posterior_draws': len(values), 'scope': 'pointwise latent original-model response under the stated posterior; conditional resampling precision'})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    while not qualified_samplers():
        if not args.wait:
            raise RuntimeError('All four coordinate/mechanism chain criteria must pass before final prediction export')
        time.sleep(20)
    comparison_rows, curves, cross_rows, variability_records = [], [], [], []
    source_truth = np.load(HERE / 'resolution/20261116/native_responses.npz')
    for noise in (20261116, 20261117):
        where = HERE / 'full' / str(noise)
        ref = load_reference(where / 'reference/frozen')
        reference_summary = weighted_summary(ref['z'], ref['weights'])
        midpoint = len(ref['z']) // 2
        native_halves = [weighted_summary(ref['z'][selection], ref['weights'][selection])
                         for selection in (slice(None, midpoint), slice(midpoint, None))]
        variability = {'observation_seed': noise, 'normalisation': 'full independent native reference coordinate SD',
            'native_reference_independent_half_population_difference': comparison(native_halves[0], native_halves[1], reference_summary),
            'half_difference_scope': 'Recorded integration variability diagnostic; no new qualification threshold or proposal input.'}
        method_summaries = {}
        target = load_target(noise)
        observed = {task['name']: target.obs.values[target.slices[task['path']]] for task in target.tasks}
        generating = {task['name']: source_truth[f'generating__base64_60__{task["name"]}'] for task in target.case['tasks']}
        gpdir = where / 'training/conditional_17/query_48_GP_reference'
        gp = json.loads((gpdir / 'gp_reference_summary.json').read_text())
        assert gp['status'] == 'complete' and gp['ESS'] >= 400
        gp_comparison = comparison(gp['summary'], reference_summary)
        comparison_rows.append({'noise_seed': noise, 'method': 'GPmean_posterior',
            'max_abs_mean_standardised': gp_comparison['max_abs_mean_standardised'],
            'covariance_standardised_frobenius': gp_comparison['covariance_standardised_frobenius'],
            'quantile_standardised_max': gp_comparison['quantile_standardised_max'],
            'reference_IS_ESS': ref['summary']['ess'], 'GP_IS_ESS': gp['ESS'],
            'source': str(gpdir / 'gp_reference_summary.json')})
        check = np.load(where / 'training/conditional_17/query_48_original_GPposterior_validation.npz')
        calibration = check['native_calibration']
        gp_native = {task['name']: calibration[:, target.slices[task['path']]] for task in target.tasks}
        gp_native['compression_z'] = check['native_heldout']
        curves.extend(curve_rows(noise, 'GPmean_posterior', gp_native, generating, observed, target.case))
        for method in ('da', 'mh'):
            directory = where / 'sampling' / f'conditional_17_{method}_marginal'
            report = json.loads((directory / 'sampling_summary.json').read_text())
            a = np.load(directory / 'chains.npz')
            posterior = a['unit_chains'][:, report['burn_per_chain']:].reshape(-1, 12)
            summary = weighted_summary(posterior, np.full(len(posterior), 1 / len(posterior)))
            method_summaries[method] = summary
            chain = a['unit_chains'][:, report['burn_per_chain']:]
            half = chain.shape[1] // 2
            chain_halves = [part.reshape(-1, 12) for part in (chain[:, :half], chain[:, half:])]
            half_summaries = [weighted_summary(part, np.full(len(part), 1/len(part))) for part in chain_halves]
            variability[method + '_first_vs_second_chain_half_difference'] = comparison(half_summaries[0], half_summaries[1], reference_summary)
            result = comparison(summary, reference_summary)
            save_json(directory / 'comparison_to_reference.json', {'summary': summary, **result,
                'reference_IS_ESS': ref['summary']['ess'], 'reference_source': str(where / 'reference/frozen'),
                'chain_criteria_qualified': True, 'samples_unthinned': True})
            comparison_rows.append({'noise_seed': noise, 'method': method,
                'max_abs_mean_standardised': result['max_abs_mean_standardised'],
                'covariance_standardised_frobenius': result['covariance_standardised_frobenius'],
                'quantile_standardised_max': result['quantile_standardised_max'],
                'reference_IS_ESS': ref['summary']['ess'],
                'coordinate_and_mechanism_Rhat': report['diagnostics']['rhat_max'],
                'coordinate_and_mechanism_ESS': report['diagnostics']['ess_min'],
                'source': str(directory / 'comparison_to_reference.json')})
            output = directory / 'native_posterior_prediction'
            output.mkdir(exist_ok=True)
            rng = np.random.default_rng(noise + 912611 + (0 if method == 'da' else 500000))
            ids = rng.choice(len(posterior), 256, replace=True)
            unique, inverse = np.unique(posterior[ids], axis=0, return_inverse=True)
            base = load_target(noise)
            base.phase = 'posthoc_' + method + '_qualified_native_predictions'
            started, cpu = time.perf_counter(), time.process_time()
            native = {}
            try:
                for task in base.case['tasks']:
                    path = output / (task['name'] + '.npz')
                    if path.exists():
                        saved = np.load(path)
                        np.testing.assert_array_equal(saved['unique_states'], unique)
                        response = saved['unique_native_response']
                    else:
                        with ThreadPoolExecutor(2) as pool:
                            response = np.asarray(list(pool.map(lambda state: base.evaluate(base.space.physical(state), task)['vector'], unique)))
                        np.savez_compressed(path, unique_states=unique, unique_native_response=response,
                            posterior_indices=ids, inverse=inverse)
                    native[task['name']] = response[inverse]
                curves.extend(curve_rows(noise, method, native, generating, observed, base.case))
                save_json(output / 'summary.json', {'posterior_draws': 256, 'unique_states': len(unique),
                    'case_seed': noise, 'method': method, 'coordinate_and_mechanism_qualified': True,
                    'heldout_original_native': True, 'native_workers': 2,
                    'source_chains': str(directory / 'chains.npz'),
                    'interval_scope': 'pointwise latent response, excluding additional observation noise'})
            finally:
                phase = 1
                while (output / f'execution_phase_{phase:02d}_events.json.gz').exists():
                    phase += 1
                save_events(base, output / f'execution_phase_{phase:02d}_events.json.gz')
                save_json(output / f'execution_phase_{phase:02d}_cost.json', {'cost': base.cost_snapshot(),
                    'wall_seconds': time.perf_counter() - started, 'python_cpu_seconds': time.process_time() - cpu,
                    'role': 'posthoc posterior/predictive validation; excluded from deployment acceleration'})
        pair = comparison(method_summaries['da'], method_summaries['mh'], reference_summary)
        variability['DA_minus_MH'] = pair
        variability_records.append(variability)
        cross_rows.append({'observation_seed': noise, 'comparison': 'DA_minus_MH',
            'max_abs_mean_standardised': pair['max_abs_mean_standardised'],
            'covariance_standardised_frobenius': pair['covariance_standardised_frobenius'],
            'quantile_standardised_max': pair['quantile_standardised_max'],
            'normalisation': 'independent native reference coordinate SD'})
    csv_file(HERE / 'sampler_posterior_comparison.csv', comparison_rows)
    csv_file(HERE / 'sampler_cross_method_comparison.csv', cross_rows)
    save_json(HERE / 'sampler_integration_variability_arrays.json', {'records': variability_records,
        'native_calls_for_this_comparison': 0, 'coordinate_arrays_retained': ['mean', 'covariance', 'q025_q50_q975'],
        'no_reference_or_sampling_inputs_modified': True})
    csv_file(HERE / 'sampler_native_predictive_curves.csv', curves)
    save_json(HERE / 'FINAL_SAMPLING_PREDICTIONS_COMPLETE.json', {'qualified_samplers': 4,
        'comparison_rows': len(comparison_rows), 'native_prediction_rows': len(curves),
        'sampling_proposals_or_reference_weights_modified': False})
    print('Final qualified HCP sampling/prediction exports complete', flush=True)


if __name__ == '__main__':
    main()
