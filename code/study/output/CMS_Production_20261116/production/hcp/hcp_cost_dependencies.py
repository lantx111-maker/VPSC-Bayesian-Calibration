"""Receipt-based, portable unions of required native HCP histories.

This module reads requests/receipts only. It never imports an executable,
constructs a solver, changes a physical cache, or evaluates a posterior.
"""
from pathlib import Path
import gzip
import hashlib
import json


def read_json(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def relative_native_path(path, root):
    """Rebase historical absolute paths after extracting the case elsewhere."""
    path, root = Path(path), Path(root).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        parts = path.parts
        for index in range(len(parts) - 1):
            if parts[index:index + 2] == ('production', 'hcp'):
                return Path(*parts[index + 2:]).as_posix()
        if not path.is_absolute():
            return path.as_posix()
        raise ValueError('Historical native path cannot be rebased: ' + str(path))


def native_cache_key(case, theta, task, adapter, templates, executable):
    payload = {'adapter': 3, 'adapter_sha256': adapter, 'executable': executable,
               'templates': templates, 'case': case, 'theta': theta, 'task': task}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


class NativeDependencyUnion:
    """A union of successful histories and prescribed numerical-failure work.

    Each selected history contributes its own immutable receipt and every
    explicit previous-attempt receipt. If it used a fallback executable, its
    lower-variant failed pair is required too. Missing/ambiguous provenance
    raises, rather than assuming zero cost. Source request IDs are deduplicated
    separately from physical receipts; no cached cold-cost sum is used.
    """
    def __init__(self, root, case=None, templates=None, executable_hashes=None, failure_indices=None, receipt_records=None):
        self.root = Path(root).resolve()
        self.case = read_json(self.root / 'config.json')['case'] if case is None else case
        self.templates = read_json(self.root / 'source_manifest.json')['templates'] if templates is None else templates
        self.executable_hashes = read_json(self.root / 'native_hierarchy_manifest.json')['ordered_executable_sha256'] if executable_hashes is None else executable_hashes
        self.failure_indices = {} if failure_indices is None else failure_indices
        self.receipt_records = {} if receipt_records is None else receipt_records
        self.receipts = {}
        self.request_ids = set()
        self.reconstructed_associations = 0
        self.sources = {}

    def _receipt(self, path, node):
        relative = relative_native_path(path, self.root)
        raw = self.receipt_records[relative] if relative in self.receipt_records else (self.root / relative).read_bytes()
        data = json.loads(raw)
        if relative in self.receipts:
            old = self.receipts[relative]
            assert old['sha256'] == hashlib.sha256(raw).hexdigest(), relative
            old['dependency_nodes'].add(node)
        else:
            measured = data.get('cpu_time_measured', data.get('cpu_seconds') is not None)
            self.receipts[relative] = {'relative_receipt_path': relative,
                'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                'cache_key': data['cache_key'], 'success': data['success'],
                'numerical_attempt': data['numerical_attempt'],
                'measured_CPU_seconds': data.get('cpu_seconds') if measured else None,
                'recorded_cost_seconds': data['cost_seconds'], 'CPU_measured': measured,
                'wall_seconds': data['wall_seconds'], 'executable_sha256': data['executable_sha256'],
                'dependency_nodes': {node}}
        for previous in data.get('previous_attempt_receipts', []):
            self._receipt(previous, node)
        return data

    def _failure_index(self, primary_cache):
        if primary_cache not in self.failure_indices:
            source = self.root / primary_cache / '.hcp_numerical_failure_index.json'
            self.failure_indices[primary_cache] = read_json(source) if source.exists() else {}
        return self.failure_indices[primary_cache]

    def add_request(self, request, node):
        request_id = request.get('request_id')
        if request_id is not None:
            self.request_ids.add(request_id)
        elif request.get('association_kind') == 'reconstructed_from_executed_chunk_and_immutable_receipt':
            self.reconstructed_associations += 1
        else:
            raise ValueError('A missing original request ID needs explicit receipt-association provenance')
        identity_label = request_id or 'reconstructed physical receipt association'
        if not request.get('success'):
            raise ValueError('An unsuccessful request needs an explicit all-attempt source: ' + identity_label)
        selected_path = Path(relative_native_path(request['run_dir'], self.root)) / 'receipt.json'
        receipt = self._receipt(selected_path, node)
        assert receipt['success']
        selected_variant = self.executable_hashes.index(receipt['executable_sha256'])
        selected_cache = selected_path.parent.parent.as_posix()
        suffix = ['', '_stressmix0p50', '_stressmix0p75'][selected_variant]
        assert not suffix or selected_cache.endswith(suffix), selected_cache
        primary_cache = selected_cache[:-len(suffix)] if suffix else selected_cache
        primary_key = native_cache_key(self.case, request['theta'], request['task'],
            receipt['adapter_sha256'], self.templates, self.executable_hashes[0])
        assert primary_key == request['cache_key'], 'Source case/template identity differs: ' + identity_label
        selected_key = native_cache_key(self.case, request['theta'], request['task'],
            receipt['adapter_sha256'], self.templates, receipt['executable_sha256'])
        assert selected_key == receipt['cache_key'], 'Selected receipt physical identity differs: ' + identity_label
        failures = self._failure_index(primary_cache)
        for variant in range(selected_variant):
            key = native_cache_key(self.case, request['theta'], request['task'],
                receipt['adapter_sha256'], self.templates, self.executable_hashes[variant])
            paths = failures.get(f'{variant}:{key}')
            if paths is None:
                raise ValueError('Missing prescribed lower-variant failures: ' + str((primary_cache, variant, key)))
            seen_attempts = set()
            for path in paths:
                failed = self._receipt(path, node)
                assert not failed['success'] and failed['cache_key'] == key
                assert failed['executable_sha256'] == self.executable_hashes[variant]
                seen_attempts.add(failed['numerical_attempt'])
            assert seen_attempts == {1, 2}, 'Incomplete prescribed failure/retry pair'

    def add_request_source(self, path, node, phases=None):
        relative = relative_native_path(path, self.root)
        source = self.root / relative
        requests = read_json(source)
        selected = [r for r in requests if phases is None or r['phase'] in phases]
        for request in selected:
            self.add_request(request, node)
        self.sources[relative] = {'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'bytes': source.stat().st_size, 'request_records': len(selected),
            'phase_filter': phases, 'dependency_node': node}

    def summary(self, nodes=None):
        records = [r for r in self.receipts.values() if nodes is None or r['dependency_nodes'].intersection(nodes)]
        return {'required_native_attempt_receipts': len(records),
            'required_successful_histories': sum(r['success'] for r in records),
            'required_failed_numerical_attempts': sum(not r['success'] for r in records),
            'native_CPU_seconds_deduplicated': sum(r['measured_CPU_seconds'] or 0. for r in records),
            'all_native_CPU_measured': all(r['CPU_measured'] for r in records),
            'unmeasured_CPU_receipts': [r['relative_receipt_path'] for r in records if not r['CPU_measured']],
            'recorded_cost_seconds_including_labelled_proxies': sum(r['recorded_cost_seconds'] for r in records),
            'native_wall_seconds_sum_deduplicated': sum(r['wall_seconds'] for r in records)}

    def portable_records(self):
        return [{**record, 'dependency_nodes': sorted(record['dependency_nodes'])}
                for _, record in sorted(self.receipts.items())]
