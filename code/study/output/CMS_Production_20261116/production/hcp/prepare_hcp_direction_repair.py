"""One prespecified own-trajectory proposal fit, seal, diagnostic and launch.

The same-noise old DA and MH trajectories receive equal total mass and all
eight chains equal mass. No likelihood/ranking selection, reference values,
generating values, proposal-selection loop or validation-dependent adaptation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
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


def record(path):
    return {'bytes': path.stat().st_size, 'sha256': digest(path)}


def dead(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError as exc:
        raise RuntimeError('Permission denied inspecting old sampler PID ' + str(pid)) from exc
    result = subprocess.run(['/bin/ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().startswith('Z')
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        # It may have exited between kill(0) and ps. Require positive evidence
        # of absence rather than treating an inspection failure as death.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError as exc:
            raise RuntimeError('Permission denied rechecking old sampler PID ' + str(pid)) from exc
        return False
    raise RuntimeError('Cannot inspect old sampler PID ' + str(pid) + ': ' + result.stderr.strip())


def wait_for_old(noise):
    while True:
        stopped = json.loads((HERE / 'legacy_kernel_stop_requests.json').read_text())
        own = [r for r in stopped['records'] if r['noise'] == noise]
        if len(own) != 2 or {r['mode'] for r in own} != {'da', 'mh'}:
            raise RuntimeError('Exactly one old DA and MH stop record is required for noise ' + str(noise))
        if all('signal_sent_unix_seconds' in r and dead(r['pid']) for r in own):
            return own
        time.sleep(5)


def prepare(noise, stop):
    from production_hcp import proposal_from
    from production_common import save_json, importance_weights
    from refine_hcp_deployment import mixture_from_own_states
    from hcp_inference import load_target
    where = HERE / 'full' / str(noise)
    warmup = where / 'inference_warmup'
    out = warmup / 'reliability_direction_v1'
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'protocol_seal.json').exists():
        begun, cpu = time.perf_counter(), time.process_time()
        base_path = out / 'pre_repair_proposal.json'
        if not base_path.exists():
            shutil.copyfile(warmup / 'frozen_inference_proposal.json', base_path)
        base = proposal_from(base_path)
        source_records, states, weights, source_indices = [], [], [], []
        for mode in ('da', 'mh'):
            original = where / 'sampling' / f'conditional_17_{mode}_marginal'
            archive = where / 'sampling_development/reliability_full_RW' / original.name
            if original.exists() and not archive.exists():
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(original), archive)
            assert archive.exists(), str(archive)
            # The outer finally retains every native request, including any
            # drained work after the last published trajectory checkpoint.
            for kind in ('events.json.gz', 'requests.json.gz', 'native_selections.json', 'cost.json'):
                p = where / f'sample_conditional_17_{mode}_{kind}'
                if p.exists():
                    destination = archive / ('legacy_outer_' + kind)
                    if not destination.exists():
                        shutil.copyfile(p, destination)
            summary = json.loads((archive / 'sampling_summary.json').read_text())
            a = np.load(archive / 'chains.npz')
            assert a['unit_chains'].shape == (4, summary['steps_per_chain'], 12)
            burn = summary['burn_per_chain']
            after = a['unit_chains'][:, burn:]
            chosen = np.linspace(0, after.shape[1]-1, min(2048, after.shape[1]), dtype=int)
            assert len(np.unique(chosen)) == len(chosen)
            for chain in range(4):
                states.append(after[chain, chosen])
                weights.append(np.full(len(chosen), 1/(8*len(chosen))))
                source_indices.append({'method': mode, 'chain': chain+1, 'indices_after_burn': chosen.tolist(),
                    'states': len(chosen), 'total_fitting_mass': .125})
            files = {str(p.relative_to(HERE)): record(p) for p in sorted(archive.rglob('*')) if p.is_file()}
            source_records.append({'method': mode, 'archive': str(archive.relative_to(HERE)),
                'steps_per_chain': summary['steps_per_chain'], 'burn_per_chain': burn,
                'Rhat': summary['diagnostics']['rhat_max'], 'ESS': summary['diagnostics']['ess_min'],
                'old_retained_samples_promoted': False, 'all_old_work_charged_to_each_final_method': True,
                'files': files})
        states, weights = np.vstack(states), np.concatenate(weights)
        assert abs(weights.sum()-1) < 1e-12
        np.savez_compressed(out / 'own_trajectory_fit_population.npz', z=states, fitting_weights=weights)
        proposal = mixture_from_own_states(base, states, weights, retained_weight=.20, clusters=8)
        save_json(out / 'proposal.json', proposal.serialise())
        covariance_source = warmup / 'frozen_RW_covariances.npz'
        covariance = np.load(covariance_source)['feature']
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        np.testing.assert_allclose((eigenvectors*eigenvalues) @ eigenvectors.T, covariance, rtol=1e-12, atol=1e-14)
        np.savez_compressed(out / 'directions.npz', eigenvalues=eigenvalues, eigenvectors=eigenvectors,
            unchanged_feature_RW_covariance=covariance)
        protocol = {'reason': 'Recorded own-trajectory exploration and native-fit proposal-geometry failure; one root-approved reliability repair',
            'observation_seed': noise, 'source_arrays': source_records, 'systematic_selection': source_indices,
            'proposal_fit': {'method_mass': {'da': .5, 'mh': .5}, 'chain_mass': .125,
                'max_evenly_spaced_states_per_chain': 2048, 'clusters': 8, 'seed': 196,
                'old_frozen_q_retained_weight': .20, 'covariance_inflation': 1.15, 'uniform_weight': .05,
                'likelihood_or_rank_selection': False, 'further_adaptation': False,
                'native_reference_or_generating_values_read': False},
            'kernel': {'independence_probability': .5, 'direction_probability': 1/12,
                'scalar_step': 'N(0, existing frozen RW eigenvalue), no sqrt(d) rescaling',
                'ratio': 'full log|J_T(current)|-log|J_T(candidate)|',
                'DA_stage1': 'unchanged GP marginal screen plus exact selected proposal ratio',
                'DA_stage2': 'original native logL difference minus same GP screen difference', 'screen_tempering': 1.},
            'sampling': {'chains': 4, 'burn_per_chain': 300, 'batch_steps': 600, 'maximum_batches': 256,
                'seed_base': 71983+noise+9000000, 'MH_seed_offset': 500000,
                'Rhat_max_strict': 1.01, 'min_coordinate_and_mechanism_ESS': 400,
                'fresh_retained_streams': True, 'old_retained_draws_merged': False},
            'validation': {'draws': 512, 'seed': noise+7182791, 'diagnostic_only': True,
                'no_validation_conditioned_change': True, 'performed_after_seal': True},
            'cost_rule': 'Each final method includes full deduplicated union of BOTH old methods, all source16 upstream AL/warmup dependencies, this fit/validation and its own retained work. Observed actual work and cold deployment union remain separate.',
            'stop_requests': stop, 'proposal_build_observed_python_CPU_seconds': time.process_time()-cpu,
            'proposal_build_wall_seconds': time.perf_counter()-begun}
        save_json(out / 'protocol.json', protocol)
        frozen_files = [out / n for n in ('protocol.json', 'proposal.json', 'directions.npz', 'pre_repair_proposal.json', 'own_trajectory_fit_population.npz')]
        frozen_files += [covariance_source, HERE / f'observations_{noise}.npz', HERE / 'config.json',
            HERE / 'observation_blocks.json', where / 'training/conditional_17/training_summary.json',
            HERE / 'production_hcp.py', HERE / 'hcp_inference.py', HERE / 'hcp_target.py',
            HERE / 'hcp_feature_direction_walk.py', HERE / 'run_hcp_direction_sampling.py',
            HERE / 'prepare_hcp_direction_repair.py', HERE / 'refine_hcp_deployment.py', HERE / 'hcp_feature_proposal.py']
        frozen_files += sorted((where / 'training/conditional_17').glob('query_48_*_gp.npz'))
        frozen_files += [HERE.parents[1] / 'reproducibility/production_common.py']
        frozen_files += [HERE.parents[3] / 'VPSC-GUI-main/src/vpsc_opt' / name
            for name in ('campaign.py', 'gp.py', 'likelihood.py', 'diagnostics.py')]
        save_json(out / 'protocol_seal.json', {'sealed_unix_seconds': time.time(),
            'frozen_files': {os.path.relpath(p, HERE): record(p) for p in frozen_files},
            'all_inputs_frozen_before_native_validation_or_retained_sampling': True})
        print('sealed own-trajectory direction protocol', noise, digest(out / 'protocol_seal.json'), flush=True)
    if not (out / 'diagnostic_validation_summary.json').exists():
        seal = json.loads((out / 'protocol_seal.json').read_text())
        for relative, entry in seal['frozen_files'].items():
            assert digest(HERE / relative) == entry['sha256'], relative
        target = load_target(noise)
        proposal = proposal_from(out / 'proposal.json')
        target.phase = 'prespecified_direction_repair_independent512_diagnostic_only'
        begun, cpu = time.perf_counter(), time.process_time()
        try:
            rng = np.random.default_rng(noise+7182791)
            z = proposal.sample(512, rng)
            logq, logp = proposal.logpdf(z), target.batch(z, workers=2)
            _, ess, logz = importance_weights(logp, logq)
            np.savez_compressed(out / 'diagnostic_validation.npz', z=z, logp=logp, logq=logq)
            save_json(out / 'diagnostic_validation_summary.json', {'draws': 512, 'ESS': ess, 'logZ': logz,
                'diagnostic_only': True, 'no_proposal_or_kernel_change_conditioned_on_diagnostic': True,
                'frozen_seal_sha256': digest(out / 'protocol_seal.json'), 'cost': target.cost_snapshot(),
                'observed_python_CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-begun})
            print('diagnostic only512 validation', noise, 'ESS', ess, flush=True)
        finally:
            from production_hcp import save_events
            save_events(target, out / 'validation_native_events.json.gz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation-seed', type=int, required=True)
    args = parser.parse_args()
    stop = wait_for_old(args.observation_seed)
    prepare(args.observation_seed, stop)
    children = []
    for mode in ('da', 'mh'):
        env = os.environ.copy()
        if args.observation_seed == 20261117:
            env['HCP_NATIVE_CACHE_DIRECTORY'] = str(HERE / 'full/20261117/sampling' / f'{mode}_direction_dedicated_native_cache/original')
        log = (HERE / f'direction_noise{args.observation_seed}_{mode}.log').open('a')
        command = [sys.executable, str(HERE / 'run_hcp_direction_sampling.py'), '--observation-seed', str(args.observation_seed), '--mode', mode]
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        children.append((mode, child, log))
        print('launched', args.observation_seed, mode, child.pid, flush=True)
    failures = []
    for mode, child, log in children:
        code = child.wait()
        log.close()
        if code:
            failures.append({'mode': mode, 'returncode': code})
    if failures:
        raise RuntimeError('Frozen direction sampler requires attention: ' + json.dumps(failures))


if __name__ == '__main__':
    main()
