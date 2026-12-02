"""One sealed, reference-only mixture fit from all current weighted native rows."""
from pathlib import Path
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
sys.path.insert(0, str(HERE.parents[1]/'reproducibility'))
import numpy as np
from prepare_hcp_direction_repair import dead
from production_common import importance_weights, importance_reference, save_json
from production_hcp import proposal_from, save_events
from refine_hcp_deployment import mixture_from_own_states
from refine_mismatch_reference import posterior_exports
from hcp_inference import load_target
from vpsc_opt.likelihood import GaussianObservation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    where = HERE/'mismatch/texture_kappa20'
    directory = where/'reference/weighted_refinement_v3'
    frozen = where/'reference/frozen'
    stopfile = HERE/'mismatch_v2_stop_request.json'
    while not stopfile.exists() or not dead(json.loads(stopfile.read_text())['pid']):
        time.sleep(5)
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory/'protocol_seal.json').exists():
        started, cpu = time.perf_counter(), time.process_time()
        summary = json.loads((frozen/'reference_summary.json').read_text())
        assert summary['status'] != 'complete'
        archive = where/'reference'/f'development_frozen_v2_N{summary["n"]}'
        assert not archive.exists()
        frozen.rename(archive)
        files = sorted(archive.glob('batch_*.npz'))
        populations = [np.load(p) for p in files]
        z, logp, logq = [np.concatenate([a[k] for a in populations]) for k in ('z', 'logp', 'logq')]
        weights, ess, logz = importance_weights(logp, logq)
        base = proposal_from(archive/'frozen_reference_proposal.json')
        proposal = mixture_from_own_states(base, z, weights, retained_weight=.35, clusters=4)
        np.savez_compressed(directory/'complete_old_weighted_population.npz', z=z, logp=logp, logq=logq, weights=weights)
        save_json(directory/'proposal.json', proposal.serialise())
        frozen.mkdir()
        save_json(frozen/'frozen_reference_proposal.json', proposal.serialise())
        protocol = {'statistical_role': 'REFERENCE ONLY; no deployment sampler input',
            'source_archive': str(archive.relative_to(HERE)), 'source_draws': len(z), 'source_ESS': ess,
            'source_logZ': logz, 'source_maximum_weight': weights.max(),
            'all_finite_native_weighted_rows_used': True, 'high_likelihood_state_selection': False,
            'fit': {'clusters': 4, 'seed': 196, 'retained_old_Student_weight': .35,
                'covariance_inflation': 1.15, 'Student_df': 7., 'uniform_probability': .05},
            'further_adaptation_or_validation_based_selection': False,
            'old_rows_in_final_independent_importance_integration': False,
            'fresh_reference': {'seed': 20261116+2882291, 'batch_size': 1024, 'max_batches': 64,
                'native_workers': 2, 'min_total_ESS': 400, 'min_half_ESS': 400/3,
                'max_half_mean_discrepancy_SD': .2, 'max_half_logZ_discrepancy': .2},
            'observed_fit_python_CPU_seconds': time.process_time()-cpu, 'fit_wall_seconds': time.perf_counter()-started,
            'previous_reference_development_cost_sources': ['mismatch/texture_kappa20/mismatch_phase_01_cost.json',
                'mismatch/texture_kappa20/reference/mode_refinement_v2/execution_phase_01_cost.json'],
            'stop_receipt': json.loads(stopfile.read_text())}
        save_json(directory/'protocol.json', protocol)
        frozen_files = files + [archive/'frozen_reference_proposal.json', archive/'reference_summary.json',
            directory/'complete_old_weighted_population.npz', directory/'proposal.json', directory/'protocol.json',
            frozen/'frozen_reference_proposal.json', HERE/'refit_mismatch_weighted_reference.py',
            HERE/'refine_hcp_deployment.py', HERE/'refit_hcp_reference.py', HERE/'hcp_feature_proposal.py',
            HERE/'resolution/20261116/mismatch_observations_texture_kappa20.npz', HERE/'config.json',
            HERE.parents[1]/'reproducibility/production_common.py']
        save_json(directory/'protocol_seal.json', {'sealed_unix_seconds': time.time(),
            'all_inputs_frozen_before_fresh_independent_final_batches': True,
            'files': {os.path.relpath(p, HERE): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in frozen_files}})
        print('mismatch weighted-reference seal', digest(directory/'protocol_seal.json'), 'trainingN',len(z),'ESS',ess,flush=True)
    seal = json.loads((directory/'protocol_seal.json').read_text())
    for relative, entry in seal['files'].items():
        assert digest(HERE/relative) == entry['sha256'], relative
    observed = np.load(HERE/'resolution/20261116/mismatch_observations_texture_kappa20.npz')
    target = load_target()
    target.obs = GaussianObservation(observed['values'], observed['covariance'])
    target.L = np.linalg.cholesky(target.obs.covariance)
    target.generating_responses = observed['generating']
    target._logs = {}
    target.save_observation(where)
    target.phase = 'reference_only_kappa20_single_weighted_mixture_v3'
    started, cpu = time.perf_counter(), time.process_time()
    try:
        proposal = proposal_from(directory/'proposal.json')
        reference = importance_reference(target, proposal, frozen, seed=20261116+2882291,
            batch_size=1024, min_ess=400, batches=2, workers=2, max_batches=64)
        posterior_exports(target, reference, where, workers=2)
        save_json(where/'MISMATCH_REFERENCE_COMPLETE.json', {'qualified': True, 'ESS': reference['summary']['ess'],
            'reference_only_weighted_fit': True, 'all12original_coefficients_free': True,
            'no_deployment_input_changed': True, 'same_nominal_noise_draw': True})
    finally:
        phase = 1
        while (directory/f'execution_phase_{phase:02d}_events.json.gz').exists():
            phase += 1
        save_events(target, directory/f'execution_phase_{phase:02d}_events.json.gz')
        save_json(directory/f'execution_phase_{phase:02d}_cost.json', {'cost': target.cost_snapshot(),
            'python_cpu_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-started,
            'native_workers': 2, 'role': 'reference-only mismatch precision; excluded from all deployment cost unions'})


if __name__ == '__main__':
    main()
