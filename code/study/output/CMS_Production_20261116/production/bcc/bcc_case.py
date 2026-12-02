"""Case-local BCC6 production inputs and posthoc discretisation audits.

No truth information is supplied to an inference/proposal constructor. This
module's audit states are explicitly posthoc and separately costed.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.linalg import block_diag, solve_triangular

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / 'VPSC-GUI-main' / 'src'
sys.path.insert(0, str(SOURCE))
from vpsc_opt.profiles import progressive_config
from vpsc_opt.solver import VPSCRunner, write_json, digest_file
from vpsc_opt.cases import parameter_space
from vpsc_opt.campaign import observation_covariance
from vpsc_opt.diagnostics import conditional_information

HERE = Path(__file__).resolve().parent
EXE = ROOT / 'output/CMS_Manuscript_Style_20261116/tools/vpsc8_macos_arm64/vpsc8'


def config(grains=128, increments=60):
    assert increments % 2 == 0
    c = progressive_config('bcc', 'development', str(EXE), grains=grains)
    c['case']['strain_steps'] = increments // 2
    c.update(seed=17, observation_seed=20261116, pilot=28, active=24,
             observation_noise=True, evidence_level='formal_native_production')
    c['production_study'] = {
        'dimensions': 6, 'groups': {'friction': 1, 'forest': 3, 'debris': 2},
        'native_increment_count': increments, 'orientation_count': grains,
        'observation_sigma_MPa': 8., 'design_seeds': [17,29,43,61,89],
        'observation_seeds': [20261116,20261117],
        'pilot_per_task': 28, 'additional_history_queries': 24,
        'strategies': ['conditional','density','joint','space_filling'],
        'free_density_law_coefficients': 6, 'fixed_density_law_coefficients': 11,
        'truth_policy': 'Observation generation and labelled posthoc diagnostics only; not inference initialisation, search, or proposals.'}
    return c


def snapshot(runner, start=0):
    events = runner.events[start:]
    return {
        'requests': len(events), 'actual_native_attempts': sum(not e['cached'] for e in events),
        'cache_hits': sum(e['cached'] for e in events),
        'failed_attempts': sum(e.get('failed',False) for e in events),
        'native_cpu_seconds': sum(e.get('cost_seconds',0.) for e in events),
        'native_process_wall_seconds_sum': sum(e.get('wall_seconds',0.) for e in events),
        'reconstructed_logical_cpu_seconds': sum(e.get('historical_cpu_seconds',e.get('cost_seconds',0.)) for e in events),
        'cpu_basis': sorted({e.get('cost_basis','unknown') for e in events})}


def compact(runner):
    """Retain verified input, receipt and parsed compressed output of NEW runs.

    Raw text outputs are compressed in place; their uncompressed hashes remain
    in native receipts. Cache reads use response.npz and are unaffected.
    """
    import gzip
    for index in runner.cache.glob('*.json'):
        meta = json.loads(index.read_text())
        run = Path(meta['run_dir'])
        comp={}
        for p in run.iterdir():
            if p.suffix.upper() == '.OUT' or p.name in ('stdout.log','stderr.log'):
                q = p.with_name(p.name + '.gz')
                original_hash=digest_file(p)
                if not q.exists():
                    with p.open('rb') as src, gzip.open(q, 'wb', compresslevel=6) as dst:
                        __import__('shutil').copyfileobj(src,dst)
                assert __import__('hashlib').sha256(gzip.decompress(q.read_bytes())).hexdigest()==original_hash
                comp[p.name]={'uncompressed_sha256':original_hash,'gzip_sha256':digest_file(q),'gzip_file':q.name}
                p.unlink()
        if comp:write_json(run/'compression_manifest.json',comp)


def prepare(workers=4):
    c = config(); case = c['case']; space = parameter_space(case)
    write_json(HERE/'config.json', c)
    write_json(HERE/'source_manifest.json', {
        'python': sys.executable, 'executable': str(EXE), 'executable_sha256': digest_file(EXE),
        'adapter_sources': {p.name:digest_file(p) for p in SOURCE.joinpath('vpsc_opt').glob('*.py')},
        'truth_usage': 'These responses generate observations or posthoc numerical audits only.',
        'actual_free_dimension': space.d,
        'all_native_dd_parameters': case['full_parameters']['bcc']})
    started = time.perf_counter()
    run = VPSCRunner(EXE, case, HERE/'audit_cache/base')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        responses = list(pool.map(lambda t:run.evaluate(case['truth'],t), case['tasks']))
    cal = [t for t in case['tasks'] if t['role']=='calibration']
    covariance = block_diag(*[observation_covariance(case,r['vector'],t) for r,t in zip(responses,case['tasks']) if t['role']=='calibration'])
    np.savez_compressed(HERE/'generating_curves.npz',
        **{t['name']:r['vector'] for r,t in zip(responses,case['tasks'])},
        **{t['name']+'_density':r['dislocation_density'] for r,t in zip(responses,case['tasks'])},
        covariance=covariance, strain=responses[0]['strain'])
    # Independent specimen/texture mismatch in the SAME native constitutive family.
    mismatch_case = deepcopy(case)
    for t in mismatch_case['tasks']: t['texture_seed']=20261118
    mismatch = VPSCRunner(EXE,mismatch_case,HERE/'audit_cache/independent_texture')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        alt = list(pool.map(lambda t:mismatch.evaluate(case['truth'],t), mismatch_case['tasks']))
    info=[]
    for task,a,b in zip(case['tasks'], responses,alt):
        delta=(b['vector']-a['vector'])*case['tau_ref_MPa']
        info.append({'task':task['name'],'rmse_MPa':float(np.sqrt(np.mean(delta**2))),
                     'max_abs_difference_MPa':float(np.max(np.abs(delta))),
                     'exceeds_assumed_observation_sigma':bool(np.max(np.abs(delta))>8.)})
    np.savez_compressed(HERE/'independent_texture_generating_curves.npz',
        **{t['name']:r['vector'] for r,t in zip(alt,mismatch_case['tasks'])},
        strain=alt[0]['strain'])
    write_json(HERE/'preparation.json', {
        'native_increment_count':2*case['strain_steps'], 'grains':case['tasks'][0]['grains'],
        'calibration_dimension':len(cal)*case['stress_samples'], 'prediction_dimension':case['stress_samples'],
        'observation_sigma_MPa':8., 'truth_used_only_for':'Generation and posthoc audits',
        'base_cost':snapshot(run), 'texture_mismatch_cost':snapshot(mismatch),
        'mismatch_texture_seed':20261118, 'nominal_texture_seed':case['tasks'][0]['texture_seed'],
        'texture_mismatch':info, 'wall_seconds':time.perf_counter()-started,
        'provenance':'Independent Haar SO(3) quaternion sample generated by cases.orientations; same native law20 and fixed physical input family.'})
    compact(run);compact(mismatch)


def refinement(states_file=None, workers=4):
    c=config(); base=c['case']; space=parameter_space(base)
    states=[('generating_posthoc',np.asarray(base['truth']))]
    if states_file:
        dat=np.load(states_file,allow_pickle=False)
        for name in dat.files:
            if np.asarray(dat[name]).shape==(space.d,):
                states.append((name,space.physical(dat[name])))
    started=time.perf_counter(); arrays={}; runners={}; records=[]
    for variant,ng,inc in [('128g60',128,60),('256g60',256,60),('128g120',128,120),('256g120',256,120)]:
        case=config(ng,inc)['case'];runner=VPSCRunner(EXE,case,HERE/'audit_cache'/variant);runners[variant]=runner
        jobs=[(name,theta,t) for name,theta in states for t in case['tasks']]
        def evaluate(job):
            name,theta,t=job
            return name,t['name'],runner.evaluate(theta,t)['vector']
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name,tname,y in pool.map(evaluate,jobs):arrays[f'{name}__{tname}__{variant}']=y
    for name,theta in states:
        for t in base['tasks']:
            key=f'{name}__{t["name"]}__';a=arrays[key+'128g60']
            for variant in ['256g60','128g120','256g120']:
                b=arrays[key+variant];delta=(b-a)*base['tau_ref_MPa']
                cov=observation_covariance(base,a,t)
                wd=solve_triangular(np.linalg.cholesky(cov),b-a,lower=True)
                records.append({'state':name,'task':t['name'],'variant':variant,
                    'rmse_MPa':float(np.sqrt(np.mean(delta**2))),
                    'max_abs_difference_MPa':float(np.max(abs(delta))),
                    'noise_whitened_l2':float(np.linalg.norm(wd)),
                    'exceeds_observation_sigma':bool(np.max(abs(delta))>8.)})
    np.savez_compressed(HERE/'refinement_curves.npz',**arrays)
    write_json(HERE/'refinement.json',{'states':[{'name':name,'theta':theta.tolist()} for name,theta in states],
        'comparisons':records,'costs':{name:snapshot(r) for name,r in runners.items()},
        'wall_seconds':time.perf_counter()-started,
        'interpretation':'Posthoc response discretisation sensitivity; posterior reweighting required if changes exceed observational error.'})
    for r in runners.values():compact(r)


def sensitivity(states_file=None,workers=4):
    case=config()['case'];space=parameter_space(case);run=VPSCRunner(EXE,case,HERE/'audit_cache/sensitivity')
    states=[('generating_posthoc',space.unit(case['truth']))]
    if states_file:
        dat=np.load(states_file,allow_pickle=False)
        states += [(n,dat[n]) for n in dat.files if np.asarray(dat[n]).shape==(space.d,)]
    tasks=[t for t in case['tasks'] if t['role']=='calibration'];records=[];arrays={}
    for name,z in states:
        for step in [.01,.02,.04]:
            points=[]
            for j in range(space.d):
                lo=z.copy();hi=z.copy();lo[j]=max(0.,z[j]-step);hi[j]=min(1.,z[j]+step)
                points += [(j,'lo',lo),(j,'hi',hi)]
            jobs=[(j,side,p,t) for j,side,p in points for t in tasks]
            def evaluate(job):
                j,side,p,t=job
                return (j,side,t['name']),run.evaluate(space.physical(p),t)['vector']
            with ThreadPoolExecutor(max_workers=workers) as pool:res=dict(pool.map(evaluate,jobs))
            columns=[]
            for j in range(space.d):
                diff=np.concatenate([res[j,'hi',t['name']]-res[j,'lo',t['name']] for t in tasks])
                columns.append(diff/(min(1.,z[j]+step)-max(0.,z[j]-step)))
            jac=np.asarray(columns).T;cov=block_diag(*[observation_covariance(case,res[0,'lo',t['name']],t) for t in tasks])
            sens=solve_triangular(np.linalg.cholesky(cov),jac,lower=True)
            groups={n:np.linalg.eigvalsh(conditional_information(sens,g)).tolist() for n,g in case['groups'].items()}
            records.append({'state':name,'step':step,'column_norms':np.linalg.norm(sens,axis=0).tolist(),
                            'singular_values':np.linalg.svd(sens,compute_uv=False).tolist(),
                            'rank_at_relative_1e_8':int(np.linalg.matrix_rank(sens,tol=1e-8*np.linalg.svd(sens,compute_uv=False)[0])),
                            'conditional_eigenvalues':groups})
            arrays[f'{name}__step{step}']=sens
    np.savez_compressed(HERE/'conditional_sensitivities.npz',**arrays)
    write_json(HERE/'conditional_sensitivity.json',{'records':records,'cost':snapshot(run),
        'scope':'Posthoc original-response local mechanism information; not supplied to design or proposals.',
        'warning':'Printed native stresses limit small-step derivatives; do not interpret formal numerical rank as practical identifiability.'})
    compact(run)


def pilots(workers=4):
    case=config()['case'];space=parameter_space(case)
    runner=VPSCRunner(EXE,case,HERE/'native_cache')
    cal=[t for t in case['tasks'] if t['role']=='calibration']
    records=[]
    for seed in [17,29,43,61,89]:
        started=time.perf_counter();ev=len(runner.events);z=space.design(28,seed)
        jobs=[(i,p,t) for i,p in enumerate(z) for t in cal]
        def evaluate(job):
            i,p,t=job
            return (i,t['name']),runner.evaluate(space.physical(p),t)['vector']
        with ThreadPoolExecutor(max_workers=workers) as pool:res=dict(pool.map(evaluate,jobs))
        np.savez_compressed(HERE/f'pilot_seed{seed}.npz',z=z,
                            **{t['name']:np.asarray([res[i,t['name']] for i in range(len(z))]) for t in cal})
        records.append({'seed':seed,'cost':snapshot(runner,ev),'wall_seconds':time.perf_counter()-started})
    write_json(HERE/'pilot_precompute.json',{'records':records,'pairing':'Identical unit-box LHS states and complete histories are reused across all strategies and noise replicates; each strategy is charged logical history cost, actual computation reported separately.'})
    compact(runner)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','refinement','sensitivity','pilots']);p.add_argument('--states');p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.stage=='prepare':prepare(args.workers)
    elif args.stage=='refinement':refinement(args.states,args.workers)
    elif args.stage=='pilots':pilots(args.workers)
    else:sensitivity(args.states,args.workers)
