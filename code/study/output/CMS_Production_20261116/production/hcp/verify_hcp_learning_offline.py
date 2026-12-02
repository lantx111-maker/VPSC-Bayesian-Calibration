"""Cache-free replay of HCP learning risk and qualified forward-KL estimates."""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
sys.dont_write_bytecode = True
import numpy as np
from offline_gp_metrics import saved_gp_mean_log_density, common_proposal_metrics

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--wait-for-full-export', action='store_true')
    parser.add_argument('--no-reuse', action='store_true',
                        help='Recompute every frozen GP metric even when prior proof files have matching hashes.')
    args = parser.parse_args()
    if args.wait_for_full_export:
        import time
        while True:
            with (HERE / 'learning_metrics.csv').open(encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) == 1960 and 'qualified_GP_normalizer_IS_ESS' in rows[0] and (HERE / 'learning_normalizer_column_audit.json').exists():
                break
            time.sleep(10)
    else:
        with (HERE / 'learning_metrics.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
    metadata = json.loads((HERE / 'gp_snapshot.json').read_text())
    source = HERE / metadata['path']
    assert digest(source) == metadata['sha256']
    spec = importlib.util.spec_from_file_location('archived_hcp_gp', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tasks = [t['name'] for t in json.loads((HERE / 'config.json').read_text())['case']['tasks'] if t['role'] == 'calibration']
    output = HERE / 'offline_learning_audit'
    output.mkdir(exist_ok=True)
    references, sources = {}, {}
    for noise in sorted({int(r['observation_seed']) for r in rows}):
        where = HERE / 'full' / str(noise) / 'reference/frozen'
        a = np.load(where / 'reference_population.npz')
        references[noise] = ({k: a[k] for k in a.files}, json.loads((where / 'reference_summary.json').read_text()),
                             np.load(HERE / f'observations_{noise}.npz'))
        for path in [where / 'reference_population.npz', where / 'reference_summary.json', HERE / f'observations_{noise}.npz']:
            sources[str(path.relative_to(HERE))] = digest(path)
    records = []
    for index, row in enumerate(rows[:args.limit] if args.limit else rows):
        noise, seed, epoch = (int(row[k]) for k in ('observation_seed', 'design_seed', 'additional_histories'))
        strategy = row['strategy']
        directory = HERE / 'full' / str(noise) / 'training' / f'{strategy}_{seed}'
        paths = [directory / f'query_{epoch:02d}_{task}_gp.npz' for task in tasks]
        normalizer = directory / f'query_{epoch:02d}_GP_reference/gp_reference_summary.json'
        local_sources = {str(p.relative_to(HERE)): digest(p) for p in paths}
        if normalizer.exists():
            local_sources[str(normalizer.relative_to(HERE))] = digest(normalizer)
        identity = f'{noise}_{strategy}_{seed}_{epoch:02d}'
        source_identity = hashlib.sha256(json.dumps({'GP': local_sources, 'fixed_sources': sources,
            'helper': digest(HERE / 'offline_gp_metrics.py'), 'row': row}, sort_keys=True).encode()).hexdigest()
        path = output / (identity + '.json')
        if not args.no_reuse and path.exists() and json.loads(path.read_text()).get('source_identity') == source_identity:
            record = json.loads(path.read_text())
        else:
            ref, summary, obs = references[noise]
            approximate = saved_gp_mean_log_density(directory, epoch, tasks, ref['z'], obs['values'], obs['covariance'], module.BlockGP)
            metrics = common_proposal_metrics(ref['logp'], approximate, ref['logq'], ref['weights'])
            risk = metrics['native_posterior_centered_log_error_risk']
            risk_se = metrics['native_posterior_centered_log_error_risk_MCSE']
            expected = [float(row['native_centered_log_error_risk']), float(row['native_centered_log_error_risk_MCSE'])]
            np.testing.assert_allclose([risk, risk_se], expected, rtol=2e-10, atol=2e-9)
            assert metrics['native_posterior_centered_log_error_risk_reliable'] == (row['native_centered_log_error_risk_reliable'].lower() == 'true')
            forward, forward_se = None, None
            reliable = metrics['KL_reliable']
            selected_ess = metrics['surrogate_IS_ESS'] if reliable else None
            selected_kind = 'same-native-reference-proposal' if reliable else 'unqualified'
            if reliable:
                forward, forward_se = metrics['KL_native_to_GPmean'], metrics['KL_native_to_GPmean_MCSE']
            elif normalizer.exists():
                gp = json.loads(normalizer.read_text())
                reliable = gp['status'] == 'complete' and gp['ESS'] >= 400 and summary['ess'] >= 400
                if reliable:
                    selected_ess = gp['ESS']
                    selected_kind = 'independent-GP-only-proposal'
                    delta = np.zeros(len(ref['z']))
                    finite = np.isfinite(ref['logp']) & np.isfinite(approximate)
                    delta[finite] = ref['logp'][finite] - approximate[finite]
                    mean = float(ref['weights'] @ delta)
                    influence = ref['weights'] * (delta - mean - 1) + 1 / len(delta)
                    variance = len(delta) / (len(delta) - 1) * (influence @ influence)
                    forward = mean + gp['logZ'] - summary['logZ']
                    forward_se = float(np.sqrt(variance + gp['logZ_MCSE_delta'] ** 2))
            assert reliable == (row['KL_forward_reliable'].lower() == 'true'), identity
            if 'same_proposal_GP_IS_ESS' in row:
                np.testing.assert_allclose(float(row['same_proposal_GP_IS_ESS']), metrics['surrogate_IS_ESS'], rtol=2e-10, atol=2e-9)
                assert row['GP_normalizer_kind'] == selected_kind, identity
                assert (row['GP_normalizer_qualified'].lower() == 'true') == reliable
                if reliable:
                    np.testing.assert_allclose(float(row['qualified_GP_normalizer_IS_ESS']), selected_ess, rtol=2e-10, atol=2e-9)
                else:
                    assert row['qualified_GP_normalizer_IS_ESS'] == ''
            difference = [0., 0.]
            if reliable:
                expected_forward = [float(row['KL_native_to_GPmean']), float(row['KL_native_to_GPmean_MCSE'])]
                np.testing.assert_allclose([forward, forward_se], expected_forward, rtol=2e-10, atol=2e-9)
                difference = np.abs(np.array([forward, forward_se]) - expected_forward).tolist()
            else:
                assert row['KL_native_to_GPmean'] == '' and row['KL_native_to_GPmean_MCSE'] == ''
            record = {'source_identity': source_identity, 'identity': identity,
                'native_calls': 0, 'source_GP_and_normalizer_sha256': local_sources,
                'risk': risk, 'risk_MCSE': risk_se,
                'risk_absolute_differences': np.abs(np.array([risk, risk_se]) - expected).tolist(),
                'forward_KL': forward, 'forward_KL_MCSE': forward_se, 'forward_qualified': reliable,
                'forward_absolute_differences': difference}
            write_json(path, record)
        records.append(record)
        if (index + 1) % 20 == 0:
            write_json(output / 'progress.json', {'completed': index + 1, 'requested': min(len(rows), args.limit) if args.limit else len(rows)})
    result = {'status': 'complete' if len(records) == 1960 else 'selected-record audit', 'records_verified': len(records),
        'passed': len(records) == 1960, 'proof_files_reused': not args.no_reuse,
        'verifier_sha256': digest(__file__),
        'native_calls': 0, 'fixed_source_sha256': sources, 'archived_GP_sha256': metadata['sha256'],
        'helper_sha256': digest(HERE / 'offline_gp_metrics.py'),
        'max_risk_or_MCSE_absolute_difference': max(max(r['risk_absolute_differences']) for r in records),
        'max_forward_KL_or_MCSE_absolute_difference': max(max(r['forward_absolute_differences']) for r in records),
        'forward_qualified_records': sum(r['forward_qualified'] for r in records),
        'policy': 'All native-centred risks replayed independently of GP normalisation. Forward KL uses original common-q formula only when qualified, otherwise its separately qualified GP normalizer. Representative reverse KL retains its independent native two-stage validation.'}
    write_json(HERE / 'offline_learning_audit_summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
