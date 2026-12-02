"""Replay every retained chain logdensity from compact original native vectors.

Export mode reads immutable physical-cache responses and verifies their
original SHA before retaining unique vectors. Offline mode needs no backend,
native executable or physical cache and reconstructs every saved logdensity.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import solve_triangular
from hcp_cost_dependencies import native_cache_key, read_json, relative_native_path

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gaussian_logp(vectors, observed, covariance):
    factor = np.linalg.cholesky(covariance)
    residual = solve_triangular(factor, (observed-vectors).T, lower=True)
    return (-.5*len(factor)*np.log(2*np.pi)-np.log(np.diag(factor)).sum()
            -.5*np.sum(residual*residual, axis=0))


def ready():
    for noise in (20261116, 20261117):
        for mode in ('da', 'mh'):
            directory = HERE / 'full' / str(noise) / 'sampling' / f'conditional_17_{mode}_marginal'
            summary = directory / 'sampling_summary.json'
            if not summary.exists() or not json.loads(summary.read_text())['diagnostics']['converged']:
                return False
            try:
                for path in directory.glob('native_requests_phase_*.json.gz'):
                    read_json(path)
            except (OSError, ValueError, EOFError):
                return False
    return True


def export_one(noise, mode):
    case = json.loads((HERE / 'config.json').read_text())['case']
    sources = json.loads((HERE / 'source_manifest.json').read_text())
    exes = json.loads((HERE / 'native_hierarchy_manifest.json').read_text())['ordered_executable_sha256']
    directory = HERE / 'full' / str(noise) / 'sampling' / f'conditional_17_{mode}_marginal'
    chains = np.load(directory / 'chains.npz')['unit_chains']
    unique, inverse = np.unique(chains.reshape(-1, 12), axis=0, return_inverse=True)
    requests, source_files = {}, {}
    for path in sorted(directory.glob('native_requests_phase_*.json.gz')):
        source_files[str(path.relative_to(HERE))] = digest(path)
        for request in read_json(path):
            if request.get('success'):
                requests[request['cache_key']] = request
    tasks = [t for t in case['tasks'] if t['role'] == 'calibration']
    blocks = json.loads((HERE / 'observation_blocks.json').read_text())
    vectors = np.empty((len(unique), max(v['stop'] for v in blocks.values())))
    adapter = {name: sources['source'][name] for name in ('solver.py', 'platform.py', 'cases.py', 'space.py', 'parameters.py', 'constitutive.py')}
    provenance = []
    lower, width = np.asarray(case['lower']), np.asarray(case['upper'])-case['lower']
    for i, z in enumerate(unique):
        theta = (lower+width*z).tolist()
        for task in tasks:
            key = native_cache_key(case, theta, task, adapter, sources['templates'], exes[0])
            request = requests[key]
            run = HERE / relative_native_path(request['run_dir'], HERE)
            receipt_path = run / 'receipt.json'
            receipt = json.loads(receipt_path.read_text())
            response_path = run / 'response.npz'
            assert receipt['success'] and digest(response_path) == receipt['response_sha256']
            response = np.load(response_path)['vector']
            block = blocks[task['path']]
            vectors[i, block['start']:block['stop']] = response
            provenance.append({'unique_state_index': i, 'task': task['name'], 'request_id': request['request_id'],
                'primary_cache_key': key, 'relative_receipt_path': str(receipt_path.relative_to(HERE)),
                'receipt_sha256': digest(receipt_path), 'response_sha256': receipt['response_sha256'],
                'response_vector_sha256': hashlib.sha256(np.ascontiguousarray(response).tobytes()).hexdigest()})
    output = HERE / 'chain_native_logp_replay'
    output.mkdir(exist_ok=True)
    identity = f'{noise}_{mode}'
    np.savez_compressed(output / f'{identity}.npz', unique_unit_states=unique,
        original_native_calibration_vectors=vectors, chain_inverse_indices=inverse.reshape(chains.shape[:2]))
    with gzip.open(output / f'{identity}_response_provenance.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for row in provenance:
            stream.write(json.dumps(row, separators=(',', ':'))+'\n')
    (output / f'{identity}_source.json').write_text(json.dumps({'unique_states': len(unique),
        'chain_draws_including_burn': int(np.prod(chains.shape[:2])), 'request_source_sha256': source_files,
        'chain_sha256': digest(directory / 'chains.npz'), 'native_calls': 0,
        'raw_cache_response_sha_verified_before_export': True}, indent=2)+'\n')


def verify_one(noise, mode):
    directory = HERE / 'full' / str(noise) / 'sampling' / f'conditional_17_{mode}_marginal'
    summary = json.loads((directory / 'sampling_summary.json').read_text())
    assert summary['diagnostics']['converged']
    a = np.load(directory / 'chains.npz')
    compact = np.load(HERE / 'chain_native_logp_replay' / f'{noise}_{mode}.npz')
    inverse, z = compact['chain_inverse_indices'], compact['unique_unit_states']
    np.testing.assert_array_equal(z[inverse], a['unit_chains'])
    obs = np.load(HERE / f'observations_{noise}.npz')
    original = gaussian_logp(compact['original_native_calibration_vectors'], obs['values'], obs['covariance'])
    np.testing.assert_allclose(original[inverse], a['log_density'], rtol=2e-11, atol=2e-7)
    return {'observation_seed': noise, 'method': mode, 'unique_original_native_states': len(z),
        'all_chain_draws_including_burn_replayed': int(inverse.size),
        'max_original_logp_absolute_difference': float(np.max(abs(original[inverse]-a['log_density'])))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if not args.offline:
        while not ready():
            if not args.wait:
                raise RuntimeError('All four strict sampler criteria must pass before native-vector export')
            time.sleep(20)
        for noise in (20261116, 20261117):
            for mode in ('da', 'mh'):
                export_one(noise, mode)
    records = [verify_one(noise, mode) for noise in (20261116, 20261117) for mode in ('da', 'mh')]
    result = {'passed': True, 'native_calls': 0, 'records': records,
        'every_saved_chain_original_logdensity_reconstructed': True, 'verifier_sha256': digest(__file__)}
    if not args.offline:
        (HERE / 'chain_native_logp_replay_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
