"""Prepare auditable native HCP12 observations and paired pilot histories.

This script only writes inside this HCP production directory. Source files and
prior archives remain read-only. All loading increments and observable meanings
come from the owning VPSC adapter, whose hashes are retained.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import json
import os
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / 'VPSC-GUI-main/src'
sys.path.insert(0, str(SOURCE))

import numpy as np
from scipy.linalg import block_diag
from vpsc_opt.profiles import progressive_config
from vpsc_opt.cases import parameter_space
from vpsc_opt.campaign import observation_covariance
from vpsc_opt.solver import VPSCRunner, write_json, digest_file
from vpsc_opt.platform import timing_summary


def make_config(observation_seed=20261116):
    executable = ROOT / 'output/CMS_Production_20261116/native_capacity512_build/vpsc8'
    if not executable.exists():
        executable = ROOT / 'output/CMS_Manuscript_Style_20261116/tools/vpsc8_macos_arm64/vpsc8'
    protocol=HERE/'native_protocol.json'
    if protocol.exists():
        executable=Path(json.loads(protocol.read_text())['executable'])
    config = progressive_config('hcp', 'development', str(executable), grains=64)
    config.update(seed=17, observation_seed=observation_seed, pilot=52, active=48,
                  posterior_states=32, candidate_count=64, mcmc_steps=4000, burn=1000)
    assert len(config['case']['parameter_names']) == 12
    assert list(map(len, config['case']['groups'].values())) == [3, 3, 3, 3]
    assert config['case']['strain_steps'] == 30  # adapter stages 2*30 native increments
    assert np.isclose(config['case']['stress_noise'] * config['case']['tau_ref_MPa'], 3.2)
    return config


def cost_report(runner, started, cpu_started):
    events = runner.events
    return dict(timing_summary(events), wall_seconds=time.perf_counter()-started,
                python_cpu_seconds=time.process_time()-cpu_started,
                requests=len(events), actual_native_calls=sum(not e.get('cached') for e in events),
                failures=sum(bool(e.get('failed')) for e in events),
                cold_native_cpu_seconds=sum(e.get('historical_cpu_seconds', e.get('cpu_seconds', 0.)) for e in events))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='*', default=[17])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    config = make_config()
    case = config['case']; space = parameter_space(case)
    write_json(HERE/'config.json', config)
    write_json(HERE/'source_manifest.json', {
        'executable':config['executable'], 'executable_sha256':digest_file(config['executable']),
        'source': {p.name:digest_file(p) for p in (SOURCE/'vpsc_opt').glob('*.py')},
        'templates': {p.name:digest_file(p) for p in (SOURCE/'vpsc_opt/templates').glob('*.sx')},
    })
    from hcp_native import HCPHierarchyRunner
    runner = HCPHierarchyRunner(config['executable'], case, HERE/'cache')
    runner.save_protocol(HERE/'native_hierarchy_manifest.json')
    started=time.perf_counter();cpu_started=time.process_time()
    generated={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(runner.evaluate,case['truth'],task):task for task in case['tasks']}
        for future in as_completed(pending):
            task=pending[future];generated[task['name']]=future.result()
            print('truth',task['name'],flush=True)
    tasks = [t for t in case['tasks'] if t['role']=='calibration']
    vectors = [generated[t['name']]['vector'] for t in tasks]
    covs = [observation_covariance(case,v,t) for v,t in zip(vectors,tasks)]
    covariance = block_diag(*covs)
    offset=0;slices={}
    for task,vector in zip(tasks,vectors):
        slices[task['name']]={'start':offset,'stop':offset+len(vector)};offset+=len(vector)
    write_json(HERE/'observation_blocks.json',slices)
    records=[{'task':t,'run_dir':generated[t['name']]['run_dir']} for t in case['tasks']]
    write_json(HERE/'generating_receipts.json',records)
    for noise_seed in [20261116,20261117]:
        rng=np.random.default_rng(noise_seed)
        # Match owning campaign's per-history multivariate draws.
        observed=np.concatenate([v+rng.multivariate_normal(np.zeros(len(v)),cov) for v,cov in zip(vectors,covs)])
        np.savez_compressed(HERE/f'observations_{noise_seed}.npz',values=observed,
                            covariance=covariance,generating=np.concatenate(vectors),
                            heldout=generated['compression_z']['vector'])
    write_json(HERE/'observation_definition.json',{
        'status':'Synthetic observations from original native solver at prescribed coefficients; same-model calibration',
        'dimensions':12,'mechanism_groups':case['groups'],
        'calibration_paths':[t['name'] for t in tasks],'heldout_path':'compression_z',
        'grains':64,'native_increments':60,'initial_texture':'Haar-weighted basal fibre kappa=25; seed20261115',
        'stress_observable':'positive native Svm von Mises Cauchy stress divided by tau_ref20MPa',
        'stress_error_MPa':3.2,'stress_error_covariance':'exp(-|eps_i-eps_j|/.02)+.25^2 I times sigma^2',
        'state_observables':'P2(c.z),P4(c.z),c.x^2-c.y^2 at strains .05,.10,.15; PTR effective reoriented domain fraction EFFR4',
        'texture_error':.05,'PTR_error':.05,'noise_seeds':[20261116,20261117],
        'law':'native extended Voce and PTR; theta1 fixed independently within each family',
        'proposal_restriction':'No generating coordinates/covariance supplied to acquisition or data-derived proposals',
    })
    for seed in args.seeds:
        filename=HERE/f'pilot_{seed}.npz'
        if filename.exists():
            print('pilot already prepared',seed,flush=True);continue
        z=space.design(52,seed);data={t['name']:np.empty((52,len(generated[t['name']]['vector']))) for t in tasks}
        done=0;failures=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending={pool.submit(runner.evaluate,space.physical(state),task):(task,j)
                     for task in tasks for j,state in enumerate(z)}
            for future in as_completed(pending):
                task,j=pending[future]
                try:
                    data[task['name']][j]=future.result()['vector']
                except Exception as exc:
                    data[task['name']][j]=np.nan
                    failures.append({'task':task['name'],'pilot_index':j,'unit_state':z[j].tolist(),
                                     'error':str(exc)})
                done+=1
                if done%16==0:print('pilot',seed,done,'/208',flush=True)
        np.savez_compressed(filename if not failures else HERE/f'pilot_{seed}_partial.npz',z=z,**data)
        if failures:write_json(HERE/f'pilot_{seed}_failures.json',failures)
        write_json(HERE/f'pilot_{seed}_cost.json',cost_report(runner,started,cpu_started))
        write_json(HERE/'prepare_events.json',runner.events)
        if failures:raise RuntimeError(f'{len(failures)} failed native pilot histories retained; no posterior was inferred')
    write_json(HERE/'prepare_events.json',runner.events)
    write_json(HERE/'prepare_native_selections.json',runner.selections)
    write_json(HERE/'prepare_cost.json',cost_report(runner,started,cpu_started))
    print(json.dumps(cost_report(runner,started,cpu_started)),flush=True)


if __name__=='__main__':main()
