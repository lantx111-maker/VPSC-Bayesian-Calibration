"""Measured CPU-only estimates for drained, unpublished legacy chunks.

The original native requests and immutable response hashes establish which
fixed-seed chunk work ran after the last published checkpoint. Replay never
starts a native executable. Its CPU is an ESTIMATE, separate from observed
execution clocks; original staging/parsing/compression are not recreated.
"""
from pathlib import Path
import argparse
import hashlib
import gzip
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
from audit_hcp_sampling_geometry import problem_for
from hcp_feature_walk import feature_mixture_sample
from hcp_cost_dependencies import native_cache_key, read_json, relative_native_path
from production_common import marginal_screen
from production_hcp import proposal_from
from vpsc_opt.likelihood import GaussianObservation, mixture_loglike


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archives_ready():
    for noise in (20261116, 20261117):
        for mode in ('da', 'mh'):
            p = HERE/'full'/str(noise)/'sampling_development/reliability_full_RW'/f'conditional_17_{mode}_marginal/legacy_outer_requests.json.gz'
            if not p.exists():
                return False
    return True


def replay_one(noise, mode):
    directory = HERE/'full'/str(noise)/'sampling_development/reliability_full_RW'/f'conditional_17_{mode}_marginal'
    summary = read_json(directory/'sampling_summary.json')
    chains = np.load(directory/'chains.npz')
    proposal = proposal_from(directory/'frozen_sampling_proposal.json')
    frozen = read_json(directory/'frozen_sampling_proposal.json')
    covariance = np.asarray(frozen['transition_kernel']['feature_RW_covariance'])
    phase = summary['execution_phases'][-1]['index']
    complete = read_json(directory/f'native_requests_phase_{phase:02d}.json.gz')
    outer = read_json(directory/'legacy_outer_requests.json.gz')
    before_ids = {r['request_id'] for r in complete}
    after = [r for r in outer if r['request_id'] not in before_ids]
    assert all(r['success'] for r in after)
    expected = {r['cache_key'] for r in after}
    lookup = {r['cache_key']: r for r in outer if r.get('success')}
    case = read_json(HERE/'config.json')['case']
    source = read_json(HERE/'source_manifest.json')
    adapter = {name: source['source'][name] for name in ('solver.py', 'platform.py', 'cases.py', 'space.py', 'parameters.py', 'constitutive.py')}
    executable = read_json(HERE/'native_hierarchy_manifest.json')['ordered_executable_sha256'][0]
    lower, width = np.asarray(case['lower']), np.asarray(case['upper'])-case['lower']
    tasks = [t for t in case['tasks'] if t['role'] == 'calibration']
    obs = np.load(HERE/f'observations_{noise}.npz')
    observation = GaussianObservation(obs['values'], obs['covariance'])
    problem = problem_for(noise)
    screen = (lambda z: marginal_screen(problem, z)) if mode == 'da' else (lambda z: 0.)
    requested, native_z, native_vectors, native_lp = set(), [], [], []
    recovered_associations = {}
    sample_run = relative_native_path(next(r['run_dir'] for r in outer if r.get('success')), HERE)
    sample_cache = Path(sample_run).parent.as_posix()
    for suffix in ('_stressmix0p50', '_stressmix0p75'):
        if sample_cache.endswith(suffix):
            sample_cache = sample_cache[:-len(suffix)]
    hashes = read_json(HERE/'native_hierarchy_manifest.json')['ordered_executable_sha256']
    local_logcache = {}

    def exact(z):
        z = np.asarray(z)
        if not np.all((z >= 0) & (z <= 1)):
            return -np.inf
        token = z.tobytes()
        if token in local_logcache:
            return local_logcache[token]
        theta = (lower+width*z).tolist()
        responses = []
        for task in tasks:
            key = native_cache_key(case, theta, task, adapter, source['templates'], executable)
            try:
                request = lookup[key]
            except KeyError:
                # SIGINT during Thread.start can leave a native worker running
                # after the outer finally snapshots its Python request list.
                # Only an already-existing physical index/hashed receipt may
                # recover that association; never fabricate a request UUID.
                request = None
                for variant, suffix in enumerate(('', '_stressmix0p50', '_stressmix0p75')):
                    variant_key = native_cache_key(case, theta, task, adapter, source['templates'], hashes[variant])
                    index = HERE/(sample_cache+suffix)/(variant_key+'.json')
                    if index.exists():
                        metadata = read_json(index)
                        if not metadata.get('success'):
                            continue
                        request = {'association_kind': 'reconstructed_from_executed_chunk_and_immutable_receipt',
                            'phase': 'legacy_drained_receipt_recovery', 'success': True,
                            'theta': theta, 'task': task, 'cache_key': key, 'run_dir': metadata['run_dir'],
                            'source_chunk_seed': summary['seed'], 'source_extension_index': extension,
                            'source_receipt_sha256': digest(HERE/relative_native_path(metadata['run_dir'], HERE)/'receipt.json'),
                            'original_request_ID_available': False}
                        recovered_associations[key] = request
                        lookup[key] = request
                        break
                if request is not None:
                    pass
                else:
                    peers = [r for r in lookup.values() if r['task']['name'] == task['name']]
                    distances = np.max(abs((np.asarray([r['theta'] for r in peers])-theta)/width), axis=1)
                    nearest = peers[int(np.argmin(distances))]
                    diagnosis = {'observation_seed': noise, 'method': mode, 'task': task['name'],
                        'missing_key': key, 'replayed_theta': theta, 'nearest_original_theta': nearest['theta'],
                        'nearest_original_cache_key': nearest['cache_key'],
                        'maximum_unit_coordinate_distance': float(distances.min()),
                        'matched_native_keys_before_failure': len(requested),
                        'source_complete_seed': summary['seed'], 'extension': extension}
                    (HERE/'legacy_drained_replay_missing_key_diagnosis.json').write_text(json.dumps(diagnosis, indent=2)+'\n')
                    raise
            run = HERE/relative_native_path(request['run_dir'], HERE)
            receipt = read_json(run/'receipt.json')
            assert digest(run/'response.npz') == receipt['response_sha256']
            responses.append(np.load(run/'response.npz')['vector'])
            if key in expected or key in recovered_associations:
                requested.add(key)
        vector = np.concatenate(responses)
        value = float(mixture_loglike(observation, vector[None], np.ones(1))[0])
        native_z.append(z.copy())
        native_vectors.append(vector)
        native_lp.append(value)
        local_logcache[token] = value
        return value

    output = HERE/'legacy_drained_replay'
    output.mkdir(exist_ok=True)
    cpu_total, wall_total, rows = 0., 0., []
    extension = summary['steps_per_chain']//600
    for chain in range(4):
        current = chains['unit_chains'][chain, -1]
        state = {'logp': float(chains['log_density'][chain, -1]),
                 'logscreen': float(screen(current)) if mode == 'da' else 0.}
        old_requested, old_native = requested.copy(), len(native_z)
        begun, cpu = time.perf_counter(), time.process_time()
        try:
            result = feature_mixture_sample(exact, screen, proposal, current, steps=600,
                seed=summary['seed']+chain*100000+extension*7919, mode=mode, state=state,
                rw_covariance=covariance, independence_probability=.5)
        except KeyError:
            if requested != old_requested or len(native_z) != old_native:
                raise RuntimeError('Legacy drain was only partially replayable; do not invent missing CPU')
            rows.append({'chain': chain+1, 'replayed': False,
                'reason': 'No native work from this fixed-seed chain was submitted before the stop signal.'})
            continue
        elapsed, python_cpu = time.perf_counter()-begun, time.process_time()-cpu
        cpu_total += python_cpu
        wall_total += elapsed
        np.savez_compressed(output/f'{noise}_{mode}_chain{chain+1}.npz',
            replayed_samples=result['samples'], replayed_log_density=result['log_density'], **result['proposal_trace'])
        rows.append({'chain': chain+1, 'replayed': True, 'steps': 600,
            'python_CPU_seconds': python_cpu, 'wall_seconds': elapsed,
            'replayed_array_role': 'CPU-replay proof only, never retained posterior samples'})
    assert requested == expected.union(recovered_associations), (noise, mode, len(requested), len(expected), len(expected-requested))
    with gzip.open(directory/'legacy_drained_receipt_associations.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(list(recovered_associations.values()), stream)
    np.savez_compressed(output/f'{noise}_{mode}_original_native_vectors.npz',
        z=native_z, native_calibration_vectors=native_vectors, original_logp=native_lp)
    return {'observation_seed': noise, 'method': mode, 'clock_kind': 'MEASURED_REPLAY_ESTIMATE',
        'native_calls': 0, 'python_CPU_seconds': cpu_total, 'wall_seconds': wall_total,
        'source_complete_steps_per_chain': summary['steps_per_chain'],
        'drained_original_native_request_records': len(after), 'drained_unique_native_request_keys': len(expected),
        'late_native_receipt_associations_without_original_request_ID': len(recovered_associations),
        'replay_native_request_set_matches_drained_work': True, 'chains': rows,
        'timing_scope': 'Deterministic unpublished legacy chunk Python transition/screen/density work using hashed cached original responses; native execution and original forward staging/parsing/compression excluded. CPU is a measured replay estimate, not actual historical execution CPU.',
        'source_sha256': {str(p.relative_to(HERE)): digest(p) for p in [directory/'chains.npz',
            directory/'sampling_summary.json', directory/'frozen_sampling_proposal.json',
            directory/f'native_requests_phase_{phase:02d}.json.gz', directory/'legacy_outer_requests.json.gz']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    while not archives_ready():
        if not args.wait:
            raise RuntimeError('All four legacy archives must be complete before drained-work replay')
        time.sleep(10)
    records = []
    for noise in (20261116, 20261117):
        for mode in ('da', 'mh'):
            result = replay_one(noise, mode)
            records.append(result)
            print(json.dumps({k: result[k] for k in ('observation_seed', 'method', 'python_CPU_seconds', 'drained_unique_native_request_keys')}), file=sys.stderr, flush=True)
    output = {'passed': True, 'native_calls': 0, 'records': records,
        'clock_kind': 'MEASURED_REPLAY_ESTIMATE', 'source_sha256': digest(__file__)}
    (HERE/'legacy_drained_python_CPU_replay_estimates.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
