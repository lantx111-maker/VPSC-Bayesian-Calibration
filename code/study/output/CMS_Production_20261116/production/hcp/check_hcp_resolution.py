"""Native orientation/increment and fixed-model mismatch checks for HCP12."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import copy
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from prepare_hcp import make_config
from hcp_native import HCPHierarchyRunner
from production_hcp import load_reference
from production_common import save_json,weighted_summary,importance_weights
from hcp_inference import load_target
from vpsc_opt.campaign import observation_covariance
from vpsc_opt.cases import parameter_space
from vpsc_opt.solver import VPSCRunner
from scipy.linalg import solve_triangular,block_diag
import numpy as np


def representatives(reference):
    z=reference['z'];w=reference['weights'];s=weighted_summary(z,w)
    mean=s['mean'];cov=s['covariance']+np.eye(z.shape[1])*1e-8
    distance=np.einsum('ni,ij,nj->n',z-mean,np.linalg.inv(cov),z-mean)
    ids=[int(np.argmin(distance)),int(np.argmax(reference['logp']))]
    e,U=np.linalg.eigh(cov);principal=(z-mean)@U[:,-1]
    order=np.argsort(principal);cdf=np.cumsum(w[order])
    ids.extend([int(order[np.searchsorted(cdf,q)]) for q in [.1,.5,.9]])
    # Representative choices are posthoc numerical checks, never supplied to
    # acquisition, proposal learning, or final chain initialisation.
    return z[ids],ids


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--observation-seed',type=int,default=20261116)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--generating-only',action='store_true')
    p.add_argument('--wait-for',type=Path)
    args=p.parse_args()
    if args.wait_for:
        while not args.wait_for.exists():time.sleep(.5)
    config=make_config(args.observation_seed);base=config['case'];space=parameter_space(base)
    out=HERE/'resolution'/str(args.observation_seed)
    if args.generating_only:out=out/'generating_only'
    out.mkdir(parents=True,exist_ok=True)
    states=[('generating',np.asarray(base['truth']))]
    if not args.generating_only:
        reference=load_reference(HERE/'full'/str(args.observation_seed)/'reference/frozen')
        z,ids=representatives(reference)
        states.extend([(f'posterior_{j+1}',space.physical(a)) for j,a in enumerate(z)])
        save_json(out/'posterior_representative_indices.json',ids)
    variants={}
    for label,grains,steps,kappa in [('base64_60',64,30,25),('grain128_60',128,30,25),
                                     ('steps64_120',64,60,25),('refined128_120',128,60,25),
                                     ('texture_kappa20',64,30,20)]:
        case=copy.deepcopy(base);case['strain_steps']=steps
        for task in case['tasks']:task['grains']=grains;task['kappa']=kappa
        variants[label]=(case,HCPHierarchyRunner(config['executable'],case,HERE/'cache'))
    if not args.generating_only:
        variants['stressmix0p75']=(copy.deepcopy(base),VPSCRunner(HERE.parents[1]/'native_stressmix_0p75_build/vpsc8',base,HERE/'cache_stressmix0p75'))
    jobs=[]
    for state,theta in states:
        for label,(case,runner) in variants.items():
            if label=='texture_kappa20' and state!='generating':continue
            if label=='stressmix0p75' and state=='generating':continue
            jobs.extend((state,theta,label,task,runner) for task in case['tasks']
                        if label!='stressmix0p75' or task['name']=='compression_x')
    results={};alternative_failures=[];begun=time.perf_counter()
    def evaluate_job(runner,theta,task,label):
        if label=='stressmix0p75':
            from hcp_native_slots import native_slot
            with native_slot():return runner.evaluate(theta,task)
        return runner.evaluate(theta,task)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(evaluate_job,runner,theta,task,label):(state,theta,label,task) for state,theta,label,task,runner in jobs}
        for future in as_completed(pending):
            state,theta,label,task=pending[future]
            try:r=future.result()
            except Exception as exc:
                if label!='stressmix0p75':raise
                alternative_failures.append({'state':state,'task':task,'error':str(exc)});continue
            results[(state,label,task['name'])]=r['vector']
            print(state,label,task['name'],flush=True)
    arrays={f'{s}__{v}__{t}':r for (s,v,t),r in results.items()}
    np.savez_compressed(out/'native_responses.npz',**arrays)
    records=[]
    for (state,label,task),value in results.items():
        if label=='base64_60':continue
        baseline=results[(state,'base64_60',task)];diff=value-baseline;m=base['stress_samples']
        C=observation_covariance(base,baseline)
        records.append({'state':state,'variant':label,'task':task,
            'stress_max_abs_MPa':float(np.max(abs(diff[:m]))*base['tau_ref_MPa']),
            'stress_RMS_MPa':float(np.sqrt(np.mean(diff[:m]**2))*base['tau_ref_MPa']),
            'texture_max_abs':float(np.max(abs(diff[m:m+9]))),'PTR_max_abs':float(np.max(abs(diff[m+9:]))),
            'whitened_RMS':float(np.linalg.norm(solve_triangular(np.linalg.cholesky(C),diff,lower=True))/np.sqrt(len(diff))),
            'exceeds_any_observation_error':bool(np.max(abs(diff[:m]))>.16 or np.max(abs(diff[m:]))>.05)})
    report={'native_checks':records,'states':{s:np.asarray(t) for s,t in states},
        'same_grain_seed':True,'orientation_sets_nested':False,
        'orientation_note':'Deterministic ensemble size changes are not nested; test combines quadrature resolution and realised-ensemble change',
        'error_thresholds':{'stress_MPa':3.2,'texture':.05,'PTR':.05},
        'wall_seconds':time.perf_counter()-begun,
        'costs':{label:{'events':runner.events,'selections':getattr(runner,'selections',[])} for label,(case,runner) in variants.items()},
        'alternative_numerical_failures':alternative_failures,
        'posterior_reference_used_only_for_posthoc_representatives':True}
    save_json(out/'resolution_summary.json',report)
    # Make controlled mismatch observations from the alternate native truth,
    # while retaining the fixed original64/60 calibration model.
    rng=np.random.default_rng(args.observation_seed)
    tasks=[t for t in base['tasks'] if t['role']=='calibration'];covs=[];noises=[]
    for task in tasks:
        C=observation_covariance(base,results[('generating','base64_60',task['name'])],task)
        covs.append(C);noises.append(rng.multivariate_normal(np.zeros(C.shape[0]),C))
    for label in ['texture_kappa20','refined128_120']:
        generated=np.concatenate([results[('generating',label,t['name'])] for t in tasks])
        observed=generated+np.concatenate(noises)
        np.savez_compressed(out/f'mismatch_observations_{label}.npz',values=observed,covariance=block_diag(*covs),
                            generating=generated,heldout=results[('generating',label,'compression_z')])


if __name__=='__main__':main()
