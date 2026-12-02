"""Final causal deployment costs from unique required physical receipts."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
sys.dont_write_bytecode = True
from hcp_cost_dependencies import NativeDependencyUnion, read_json, relative_native_path

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ready():
    for noise in (20261116, 20261117):
        for mode in ('da', 'mh'):
            directory = HERE / 'full' / str(noise) / 'sampling' / f'conditional_17_{mode}_marginal'
            p = directory / 'sampling_summary.json'
            if not p.exists() or not read_json(p)['diagnostics']['converged']:
                return False
            if not (directory / 'comparison_to_reference.json').exists():
                return False
    return (HERE / 'legacy_drained_python_CPU_replay_estimates.json').exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    while not ready():
        if not args.wait:
            raise RuntimeError('Four qualified samplers, accuracy arrays and historical-drain clock provenance are required')
        time.sleep(20)
    union = NativeDependencyUnion(HERE)
    nodes, fixed_sources = {}, {}
    replay = read_json(HERE / 'startup_python_replay_estimates.json')
    replay_by_name = {r['stage']: r for r in replay['stages']}
    drain = read_json(HERE / 'legacy_drained_python_CPU_replay_estimates.json')
    assert drain['passed'] and drain['native_calls'] == 0
    drain_by_name = {(r['observation_seed'], r['method']): r for r in drain['records']}

    def observe(path, field):
        relative = str(path.relative_to(HERE))
        fixed_sources[relative] = {'sha256': digest(path), 'bytes': path.stat().st_size}
        data = read_json(path)
        for part in field.split('.'):
            data = data[part]
        return float(data)

    def node(name, dependencies=(), requests=(), clocks=(), replay_stages=(), role='proposal'):
        entry = {'dependencies': list(dependencies), 'statistical_role': role,
            'observed_python_CPU_seconds': 0., 'measured_replay_estimate_python_CPU_seconds': 0.,
            'observed_clock_sources': [], 'replay_clock_sources': []}
        for source, phases in requests:
            union.add_request_source(source, name, phases)
        for path, field in clocks:
            value = observe(path, field)
            entry['observed_python_CPU_seconds'] += value
            entry['observed_clock_sources'].append({'path': str(path.relative_to(HERE)), 'field': field, 'value': value})
        for stage, multiplier in replay_stages:
            record = replay_by_name[stage]
            value = record['python_CPU_seconds'] * multiplier
            entry['measured_replay_estimate_python_CPU_seconds'] += value
            entry['replay_clock_sources'].append({'path': 'startup_python_replay_estimates.json',
                'stage': stage, 'multiplier': multiplier, 'value': value, 'clock_kind': 'MEASURED_REPLAY_ESTIMATE'})
        nodes[name] = entry

    f16, f17 = HERE / 'full/20261116', HERE / 'full/20261117'
    w16, w17 = f16 / 'inference_warmup', f17 / 'inference_warmup'
    node('AL16', requests=[(f16/'training/conditional_17/native_requests.json.gz', None)],
        clocks=[(f16/'training/conditional_17/training_summary.json', 'python_cpu_seconds')], role='GP_training_and_acquisition')
    node('own_native_fit16', requests=[(f16/'warmup_conditional_17_da_requests.json.gz', ['inference_original_warmup'])],
        clocks=[(w16/'original_proposal_warmup.json', 'python_cpu_seconds')])
    node('native_covariance16', requests=[(w16/'native_covariance_repair_v3_requests.json.gz', None)],
        clocks=[(w16/'native_covariance_repair_v3.json', 'python_cpu_seconds')])
    node('native_scale16', requests=[(f16/'native_scale_conditional_17_da_requests.json.gz', None)],
        replay_stages=[('native_scale_adaptation_statistics', 1)])
    node('feature16', requests=[(w16/'voce_feature_v4/native_requests.json.gz', None)],
        clocks=[(w16/'voce_feature_v4/adaptation_cost.json', 'python_cpu_seconds')],
        replay_stages=[('finite_shear_feature_initial_fit', 1)])
    node('RW_probe16', requests=[(w16/'RW_kernel_probe/native_requests.json.gz', None)],
        clocks=[(w16/'sampling_kernel_decision.json', 'python_cpu_seconds')])
    qv4 = f16/'sampling_warmup/conditional_17_da_marginal'
    node('qV4_discarded_own_chain16', requests=[(p, None) for p in sorted(qv4.glob('native_requests_phase_*.json.gz'))],
        clocks=[(qv4/'sampling_summary.json', 'python_cpu_seconds')])
    qv4_loading_path = HERE/'legacy_qV4_input_loading_replay_estimate.json'
    qv4_loading = read_json(qv4_loading_path)
    assert qv4_loading['passed'] and qv4_loading['native_calls'] == 0
    qv4_processes = len(read_json(qv4/'sampling_summary.json').get('execution_phases', [None]))
    nodes['qV4_discarded_own_chain16']['measured_replay_estimate_python_CPU_seconds'] += qv4_loading['python_CPU_seconds']*qv4_processes
    nodes['qV4_discarded_own_chain16']['replay_clock_sources'].append({'path': qv4_loading_path.name,
        'multiplier': qv4_processes, 'value': qv4_loading['python_CPU_seconds']*qv4_processes,
        'clock_kind': 'MEASURED_REPLAY_ESTIMATE', 'scope': qv4_loading['timing_scope']})
    node('qV5_own_pilots16', requests=[(w16/'own_chain_mixture_v5/native_requests.json.gz', None)],
        clocks=[(w16/'own_chain_mixture_v5/refinement_cost.json', 'python_cpu_seconds')],
        replay_stages=[('own_discarded_chain_initial_mixture_fit', 1)])
    upstream16 = ['AL16', 'own_native_fit16', 'native_covariance16', 'native_scale16', 'feature16',
                  'RW_probe16', 'qV4_discarded_own_chain16', 'qV5_own_pilots16']
    node('q16V5_construction', dependencies=upstream16)
    node('AL17', requests=[(f17/'training/conditional_17/native_requests.json.gz', None)],
        clocks=[(f17/'training/conditional_17/training_summary.json', 'python_cpu_seconds')], role='GP_training_and_acquisition')
    node('own_native_fit_and_initial_decision17', requests=[(w17/'native_requests.json.gz', None)],
        clocks=[(w17/'final_warmup_summary_independent_lowESS_v1.json', 'python_cpu_seconds')])
    node('chronological_q16_warmstart17', dependencies=['q16V5_construction'],
        requests=[(w17/'chronological_warmstart_v2/native_requests.json.gz', None)],
        clocks=[(w17/'final_warmup_summary.json', 'python_cpu_seconds')])
    for noise in (20261116, 20261117):
        where = HERE/'full'/str(noise)
        for mode in ('da', 'mh'):
            archive = where/'sampling_development/reliability_full_RW'/f'conditional_17_{mode}_marginal'
            summary = read_json(archive/'sampling_summary.json')
            request_paths = sorted(archive.glob('native_requests_phase_*.json.gz'))
            request_paths.append(archive/'legacy_outer_requests.json.gz')
            late_associations = archive/'legacy_drained_receipt_associations.json.gz'
            if late_associations.exists():
                request_paths.append(late_associations)
            name = f'legacy_{noise}_{mode}'
            node(name, requests=[(p, None) for p in request_paths],
                clocks=[(archive/'sampling_summary.json', 'python_cpu_seconds')],
                replay_stages=[(f'loading_frozen_sampling_inputs_{noise}', len(summary.get('execution_phases', [None])))])
            record = drain_by_name[(noise, mode)]
            assert record['replay_native_request_set_matches_drained_work']
            nodes[name]['measured_replay_estimate_python_CPU_seconds'] += record['python_CPU_seconds']
            nodes[name]['replay_clock_sources'].append({'path': 'legacy_drained_python_CPU_replay_estimates.json',
                'method': mode, 'observation_seed': noise, 'value': record['python_CPU_seconds'],
                'clock_kind': 'MEASURED_REPLAY_ESTIMATE', 'scope': record['timing_scope']})
        repair = where/'inference_warmup/reliability_direction_v1'
        node(f'new_direction_fit_{noise}', clocks=[(repair/'protocol.json', 'proposal_build_observed_python_CPU_seconds')])
        node(f'new_direction_diagnostic_{noise}', requests=[(repair/'validation_native_requests.json.gz', None)],
            clocks=[(repair/'diagnostic_validation_summary.json', 'observed_python_CPU_seconds')])
        upstream = (['q16V5_construction'] if noise == 20261116 else
                    ['AL17', 'own_native_fit_and_initial_decision17', 'chronological_q16_warmstart17'])
        upstream += [f'legacy_{noise}_da', f'legacy_{noise}_mh', f'new_direction_fit_{noise}', f'new_direction_diagnostic_{noise}']
        node(f'new_shared_startup_{noise}', dependencies=upstream)
        for mode in ('da', 'mh'):
            directory = where/'sampling'/f'conditional_17_{mode}_marginal'
            node(f'new_retained_{noise}_{mode}', dependencies=[f'new_shared_startup_{noise}'],
                requests=[(p, None) for p in sorted(directory.glob('native_requests_phase_*.json.gz'))],
                clocks=[(directory/'sampling_summary.json', 'python_cpu_seconds'),
                        (directory/'startup_observed_python_clock.json', 'python_CPU_seconds')], role='retained_sampling')

    def closure(start):
        found = {start}
        for name in nodes[start]['dependencies']:
            found.update(closure(name))
        return found

    rows = []
    for noise in (20261116, 20261117):
        for mode in ('da', 'mh'):
            directory = HERE/'full'/str(noise)/'sampling'/f'conditional_17_{mode}_marginal'
            report, accuracy = read_json(directory/'sampling_summary.json'), read_json(directory/'comparison_to_reference.json')
            assert report['diagnostics']['converged']
            required = closure(f'new_retained_{noise}_{mode}')
            native = union.summary(required)
            assert native['all_native_CPU_measured'], native['unmeasured_CPU_receipts']
            python_observed = sum(nodes[n]['observed_python_CPU_seconds'] for n in required)
            python_replay = sum(nodes[n]['measured_replay_estimate_python_CPU_seconds'] for n in required)
            gp = sum(nodes[n]['observed_python_CPU_seconds'] for n in required if nodes[n]['statistical_role'] == 'GP_training_and_acquisition')
            current_python = report['python_cpu_seconds']
            observed_startup = python_observed-current_python-gp
            total = native['native_CPU_seconds_deduplicated']+python_observed+python_replay
            rows.append({'observation_seed': noise, 'method': mode, 'converged': True,
                'coordinate_and_mechanism_rhat_max': report['diagnostics']['rhat_max'],
                'coordinate_and_mechanism_ESS_min': report['diagnostics']['ess_min'],
                'steps_per_chain': report['steps_per_chain'], 'burn_in_per_chain': report['burn_per_chain'], 'chains': 4,
                'acceptance': report['acceptance'], 'stage1_acceptance': report['stage1_acceptance'],
                'native_CPU_sampling': report['cost']['native_cost_seconds_actual'],
                'native_CPU_deployment_total_deduplicated': native['native_CPU_seconds_deduplicated'],
                'CPU_deployment_total': total, 'CPU_per_minimum_ESS_deployment_total': total/report['diagnostics']['ess_min'],
                'GP_training_and_acquisition_python_CPU': gp,
                'GP_proposal_build_and_sealing_python_CPU': observed_startup+python_replay,
                'sampling_python_CPU_seconds': current_python, 'sampling_wall_seconds': report['wall_seconds'],
                'max_abs_mean_standardised': accuracy['max_abs_mean_standardised'],
                'covariance_standardised_frobenius': accuracy['covariance_standardised_frobenius'],
                'quantile_standardised_max': accuracy['quantile_standardised_max'],
                'observed_python_CPU_deployment_total': python_observed,
                'measured_replay_estimate_python_CPU_deployment_total': python_replay,
                'observed_proposal_and_input_preparation_python_CPU': observed_startup,
                'required_native_attempt_receipts': native['required_native_attempt_receipts'],
                'required_dependency_nodes': '|'.join(sorted(required)),
                'source': str((directory/'sampling_summary.json').relative_to(HERE)),
                'CPU_scope': 'Unique required native physical-attempt receipts + observed Python + separately labelled measured replay estimates. Historical target-cache construction and forward staging/parsing/compression not recreated by replay; interpreter/module import CPU excluded. Actual retained sampling native CPU is shown separately. Reference/normalizer/heldout/audit work excluded from deployment.'})
    graph = {'passed': True, 'native_calls': 0, 'nodes': nodes, 'fixed_source_files': fixed_sources,
        'native_request_sources': union.sources, 'method_dependency_closures': {
            f'{noise}_{mode}': sorted(closure(f'new_retained_{noise}_{mode}'))
            for noise in (20261116, 20261117) for mode in ('da', 'mh')},
        'causal_chronology': 'Noise17 inherits historical q16V5 construction only; the new noise16 repair and its old retained methods are not inputs to noise17.',
        'receipt_union_policy': 'Exact immutable selected-success receipts, explicit success retry predecessors and indexed prescribed lower-variant failure/retry pairs; deduplicate receipt identities. Unmeasured CPU raises; no cached cold-cost summation.',
        'replay_clock_kind': 'MEASURED_REPLAY_ESTIMATE, distinct from observed execution',
        'verifier_source_sha256': digest(__file__)}
    with gzip.open(HERE/'deployment_dependency_receipt_unions.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for record in union.portable_records():
            stream.write(json.dumps(record, separators=(',', ':'))+'\n')
    graph['dependency_receipt_union_sha256'] = digest(HERE/'deployment_dependency_receipt_unions.jsonl.gz')
    failure_snapshot = {'scope': 'Exact in-memory numerical-failure maps consulted while rebuilding required dependency unions; every used receipt independently verified. Unused labels can also describe development histories.',
        'indices': {name: {'entries': {label: [relative_native_path(p, HERE) for p in paths]
            for label, paths in records.items()}} for name, records in union.failure_indices.items()}}
    (HERE/'native_failure_index_snapshot.json').write_text(json.dumps(failure_snapshot, indent=2)+'\n')
    for p in (HERE/'startup_python_replay_estimates.json', HERE/'legacy_drained_python_CPU_replay_estimates.json', qv4_loading_path):
        fixed_sources[p.name] = {'sha256': digest(p), 'bytes': p.stat().st_size}
    p = HERE/'native_failure_index_snapshot.json'
    fixed_sources[p.name] = {'sha256': digest(p), 'bytes': p.stat().st_size}
    (HERE/'deployment_dependency_graph.json').write_text(json.dumps(graph, indent=2)+'\n')
    with (HERE/'sampler_cost_and_accuracy.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'passed': True, 'native_calls': 0, 'qualified_methods': len(rows),
        'sampler_cost_and_accuracy_sha256': digest(HERE/'sampler_cost_and_accuracy.csv')}, indent=2))


if __name__ == '__main__':
    main()
