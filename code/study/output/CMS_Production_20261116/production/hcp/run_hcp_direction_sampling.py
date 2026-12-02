"""Launch/resume one sealed original-target direction-kernel sampler."""
from pathlib import Path
import argparse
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


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    startup_cpu, startup_wall = time.process_time(), time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation-seed', type=int, required=True)
    parser.add_argument('--mode', choices=['da', 'mh'], required=True)
    args = parser.parse_args()
    where = HERE / 'full' / str(args.observation_seed)
    sealed = where / 'inference_warmup/reliability_direction_v1'
    seal_path = sealed / 'protocol_seal.json'
    seal = json.loads(seal_path.read_text())
    for relative, entry in seal['frozen_files'].items():
        path = HERE / relative
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], relative
    from hcp_inference import load_target
    from production_hcp import load_problem, proposal_from, save_events
    from production_common import save_json
    from hcp_feature_direction_walk import corrected_direction_chains
    target = load_target(args.observation_seed)
    target.save_observation(where)
    problem = load_problem(target, where / 'training/conditional_17')
    proposal = proposal_from(sealed / 'proposal.json')
    directions = np.load(sealed / 'directions.npz')
    out = where / 'sampling' / f'conditional_17_{args.mode}_marginal'
    save_json(out / 'startup_observed_python_clock.json', {
        'clock_kind': 'OBSERVED_EXECUTION',
        'python_CPU_seconds': time.process_time()-startup_cpu,
        'wall_seconds': time.perf_counter()-startup_wall,
        'scope': 'Frozen-file guards, zero-native target construction, saved GP/proposal/eigenbasis loading, and observation publication; starts at main entry after interpreter/module imports.',
        'native_calls': 0})
    try:
        corrected_direction_chains(target, problem, proposal, out,
            seed=71983+args.observation_seed+9000000+(0 if args.mode == 'da' else 500000),
            mode=args.mode, batch_steps=600, burn=300, max_extensions=256, screen_kind='marginal', workers=4,
            eigenvalues=directions['eigenvalues'], eigenvectors=directions['eigenvectors'], independence_probability=.5,
            frozen_contract={'protocol_seal_sha256': digest(seal_path), 'files': seal['frozen_files']})
    finally:
        save_events(target, out / 'outer_execution_events.json.gz')
        save_json(out / 'outer_execution_cost.json', target.cost_snapshot())


if __name__ == '__main__':
    main()
