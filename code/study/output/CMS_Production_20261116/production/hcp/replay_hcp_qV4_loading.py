"""Measured replay estimate of the historical qV4 frozen-input loading CPU."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from audit_hcp_sampling_geometry import problem_for
from production_hcp import proposal_from

HERE = Path(__file__).resolve().parent


def main():
    path = HERE/'full/20261116/sampling_warmup/conditional_17_da_marginal/frozen_sampling_proposal.json'
    started, cpu = time.perf_counter(), time.process_time()
    problem = problem_for(20261116)
    proposal = proposal_from(path)
    original = json.loads(path.read_text())
    for name in ('weights', 'means', 'covariances', 'lower', 'upper', 'fixed_theta1'):
        np.testing.assert_array_equal(np.asarray(proposal.serialise()[name]), np.asarray(original[name]))
    result = {'passed': True, 'native_calls': 0, 'clock_kind': 'MEASURED_REPLAY_ESTIMATE',
        'python_CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-started,
        'functional_output_validation': 'Every original frozen qV4 weight/mean/covariance/coordinate-map array reproduced exactly; same saved GP checkpoints and observations loaded.',
        'timing_scope': 'Saved GP/observation and old qV4 loading/constructor CPU after module import. No native execution, target-cache construction, original forward staging/parsing/compression or interpreter imports recreated.',
        'proposal_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (HERE/'legacy_qV4_input_loading_replay_estimate.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
