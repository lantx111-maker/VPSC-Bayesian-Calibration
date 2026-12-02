"""Measure missing cheap startup clocks with frozen native responses only."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from hcp_inference import LogitStudentMixture, adapt_logit
from hcp_feature_proposal import data_derived_feature_base
from refine_hcp_deployment import mixture_from_own_states
from production_hcp import proposal_from
from production_common import save_json
from vpsc_opt.campaign import ActiveProblem
from vpsc_opt.gp import BlockGP
from vpsc_opt.likelihood import GaussianObservation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NoNativeTarget:
    def __init__(self, case):
        self.case = case
        self.space = SimpleNamespace(d=12, lower=np.asarray(case['lower']), upper=np.asarray(case['upper']))
        self.runner = SimpleNamespace(events=[])

    def batch(self, *args, **kwargs):
        raise AssertionError('Native calls are forbidden in startup clock replay')

    def cost_snapshot(self, *args, **kwargs):
        return {'native_histories': 0, 'history_requests': 0, 'cpu_time_measured': True,
                'native_cost_seconds_actual': 0., 'native_cost_seconds_cold': 0.}


def proposal_equality(proposal, expected_path):
    actual = proposal.serialise()
    expected = json.loads(expected_path.read_text())
    differences = {}
    for key in ('weights', 'means', 'covariances'):
        x, y = np.asarray(actual[key]), np.asarray(expected[key])
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=2e-12)
        differences[key] = float(np.max(abs(x - y)))
    for key in ('gamma', 'df', 'uniform_weight'):
        if key in expected:
            assert actual[key] == expected[key]
    return {'frozen_original': str(expected_path.relative_to(HERE)), 'sha256': digest(expected_path),
            'maximum_absolute_array_differences': differences}


def main():
    case = json.loads((HERE / 'config.json').read_text())['case']
    fake = NoNativeTarget(case)
    warmup = HERE / 'full/20261116/inference_warmup'
    output = HERE / 'startup_python_replay'
    output.mkdir(exist_ok=True)
    stages = []

    def timed(name, function, expected=None):
        capture = io.StringIO()
        start, cpu = time.perf_counter(), time.process_time()
        with contextlib.redirect_stdout(capture):
            result = function()
        cpu_seconds, wall_seconds = time.process_time() - cpu, time.perf_counter() - start
        verified = proposal_equality(result, expected) if expected is not None else {'frozen_input_loading_only': True}
        stages.append({'stage': name, 'clock_kind': 'MEASURED_REPLAY_ESTIMATE', 'python_CPU_seconds': cpu_seconds,
            'wall_seconds': wall_seconds, 'functional_output_validation': verified, 'native_calls': 0})
        (output / (name + '.log')).write_text(capture.getvalue())
        return result

    replay = output / 'native_scale_v3'
    replay.mkdir(exist_ok=True)
    native_scale = warmup / 'native_scale_v3'
    inputs = sorted(native_scale.glob('adaptive_*.npz'))
    for path in inputs:
        shutil.copy2(path, replay / path.name)
    base = LogitStudentMixture.from_dict(json.loads((warmup / 'base_proposal_native_scale_v3.json').read_text()))
    timed('native_scale_adaptation_statistics', lambda: adapt_logit(fake, base, replay,
        seed=128713 + 20261116, populations=len(inputs), population_size=len(np.load(inputs[0])['z']), workers=1)[0],
        warmup / 'frozen_inference_proposal_v3.json')
    timed('finite_shear_feature_initial_fit', lambda: data_derived_feature_base(fake, warmup)[0],
        warmup / 'voce_feature_v4/initial_feature_proposal.json')

    def initial_chain_mixture():
        source = HERE / 'full/20261116/sampling_warmup/conditional_17_da_marginal'
        summary = json.loads((source / 'sampling_summary.json').read_text())
        a = np.load(source / 'chains.npz')
        z = a['unit_chains'][:, summary['burn_per_chain']:].reshape(-1, 12)
        original = proposal_from(warmup / 'frozen_inference_proposal_v4.json')
        return mixture_from_own_states(original, z, np.ones(len(z)))
    timed('own_discarded_chain_initial_mixture_fit', initial_chain_mixture,
          warmup / 'own_chain_mixture_v5/initial_proposal.json')

    for noise in (20261116, 20261117):
        def load_inputs(noise=noise):
            obs = np.load(HERE / f'observations_{noise}.npz')
            observation = GaussianObservation(obs['values'], obs['covariance'])
            gps = {}
            directory = HERE / 'full' / str(noise) / 'training/conditional_17'
            for task in (task for task in case['tasks'] if task['role'] == 'calibration'):
                a = np.load(directory / f'query_48_{task["name"]}_gp.npz')
                gps[task['name']] = BlockGP(length_scale=a['length_scale'], nugget=float(a['nugget'])).fit(
                    a['x'], a['y'], output_cov=a['output_covariance'], optimise=False)
            blocks = json.loads((HERE / 'observation_blocks.json').read_text())
            slices = {key: slice(v['start'], v['stop']) for key, v in blocks.items()}
            ActiveProblem(case, observation, gps, slices)
            return proposal_from(HERE / 'full' / str(noise) / 'inference_warmup/frozen_inference_proposal.json')
        timed(f'loading_frozen_sampling_inputs_{noise}', load_inputs,
              HERE / 'full' / str(noise) / 'inference_warmup/frozen_inference_proposal.json')
    report = {'status': 'complete', 'passed': True, 'native_calls': 0,
        'clock_kind': 'MEASURED_REPLAY_ESTIMATE', 'stages': stages,
        'timing_scope': 'CPU of saved-response adaptation statistics, initial proposal fits and frozen-GP/proposal/observation loading on this host.',
        'excluded_from_replay': 'Native forward execution and original forward staging/parsing/compression overhead are not recreated. These clocks are not actual historical execution CPU.',
        'original_measured_clocks_remain_separate': True,
        'source_sha256': {'script': digest(__file__), 'hcp_inference.py': digest(HERE / 'hcp_inference.py'),
            'hcp_feature_proposal.py': digest(HERE / 'hcp_feature_proposal.py'),
            'refine_hcp_deployment.py': digest(HERE / 'refine_hcp_deployment.py')},
        'numpy_version': np.__version__}
    save_json(HERE / 'startup_python_replay_estimates.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
