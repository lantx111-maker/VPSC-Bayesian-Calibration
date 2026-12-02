"""Rebuild final HCP causal cost unions from portable original receipts only."""
from pathlib import Path
import base64
import csv
import gzip
import hashlib
import json
import math
import sys
sys.dont_write_bytecode = True
from hcp_cost_dependencies import NativeDependencyUnion, read_json
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=2e-12, abs_tol=1e-8), (actual, expected)


def main():
    graph = read_json(HERE/'deployment_dependency_graph.json')
    assert graph['passed']
    union_path = HERE/'deployment_dependency_receipt_unions.jsonl.gz'
    assert digest(union_path) == graph['dependency_receipt_union_sha256']
    with gzip.open(union_path, 'rt', encoding='utf-8') as stream:
        archived = {r['relative_receipt_path']: r for r in map(json.loads, stream)}
    store = {}
    with gzip.open(HERE/'native_attempt_receipts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            relative = record['relative_receipt_path']
            if relative not in archived:
                continue
            raw = (base64.b64decode(record['original_receipt_base64']) if 'original_receipt_base64' in record else
                   (json.dumps(record['receipt'], indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode())
            assert hashlib.sha256(raw).hexdigest() == record['receipt_sha256'] == archived[relative]['sha256']
            store[relative] = raw
    assert set(store) == set(archived)
    snapshot = read_json(HERE/'native_failure_index_snapshot.json')
    indices = {name: record['entries'] for name, record in snapshot['indices'].items()}
    reconstructed = NativeDependencyUnion(HERE, failure_indices=indices, receipt_records=store)
    for relative, source in graph['native_request_sources'].items():
        path = HERE/relative
        assert digest(path) == source['sha256'] and path.stat().st_size == source['bytes']
        reconstructed.add_request_source(path, source['dependency_node'], source['phase_filter'])
    actual = {r['relative_receipt_path']: r for r in reconstructed.portable_records()}
    assert actual == archived
    for relative, source in graph['fixed_source_files'].items():
        path = HERE/relative
        assert digest(path) == source['sha256'] and path.stat().st_size == source['bytes']
    for name, node in graph['nodes'].items():
        observed = 0.
        for clock in node['observed_clock_sources']:
            value = read_json(HERE/clock['path'])
            for part in clock['field'].split('.'):
                value = value[part]
            close(value, clock['value'])
            observed += value
        close(observed, node['observed_python_CPU_seconds'])
        replay = 0.
        for clock in node['replay_clock_sources']:
            source = read_json(HERE/clock['path'])
            if 'stage' in clock:
                value = next(r['python_CPU_seconds'] for r in source['stages'] if r['stage'] == clock['stage'])
            elif 'method' in clock:
                value = next(r['python_CPU_seconds'] for r in source['records']
                    if r['observation_seed'] == clock['observation_seed'] and r['method'] == clock['method'])
            else:
                value = source['python_CPU_seconds']
            value *= clock.get('multiplier', 1)
            close(value, clock['value'])
            replay += value
        close(replay, node['measured_replay_estimate_python_CPU_seconds'])
    with (HERE/'sampler_cost_and_accuracy.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for row in rows:
        noise, mode = int(row['observation_seed']), row['method']
        required = set(graph['method_dependency_closures'][f'{noise}_{mode}'])
        native = reconstructed.summary(required)
        assert native['all_native_CPU_measured']
        observed = sum(graph['nodes'][n]['observed_python_CPU_seconds'] for n in required)
        replay = sum(graph['nodes'][n]['measured_replay_estimate_python_CPU_seconds'] for n in required)
        total = native['native_CPU_seconds_deduplicated']+observed+replay
        close(row['native_CPU_deployment_total_deduplicated'], native['native_CPU_seconds_deduplicated'])
        close(row['observed_python_CPU_deployment_total'], observed)
        close(row['measured_replay_estimate_python_CPU_deployment_total'], replay)
        close(row['CPU_deployment_total'], total)
        close(row['CPU_per_minimum_ESS_deployment_total'], total/float(row['coordinate_and_mechanism_ESS_min']))
        directory = HERE/'full'/str(noise)/'sampling'/f'conditional_17_{mode}_marginal'
        report, accuracy = read_json(directory/'sampling_summary.json'), read_json(directory/'comparison_to_reference.json')
        assert report['diagnostics']['converged'] and row['converged'] == 'True'
        assert report['diagnostics']['rhat_max'] < 1.01 and report['diagnostics']['ess_min'] >= 400
        close(row['native_CPU_sampling'], report['cost']['native_cost_seconds_actual'])
        for field in ('max_abs_mean_standardised', 'covariance_standardised_frobenius', 'quantile_standardised_max'):
            close(row[field], accuracy[field])
    print(json.dumps({'passed': True, 'native_calls': 0, 'method_rows_reconstructed': len(rows),
        'required_original_receipts_reconstructed': len(store),
        'request_IDs_fabricated': 0, 'reconstructed_late_receipt_associations': reconstructed.reconstructed_associations,
        'verifier_sha256': digest(__file__)}, indent=2))


if __name__ == '__main__':
    main()
