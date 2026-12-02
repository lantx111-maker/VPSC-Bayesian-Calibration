"""Final GP-only learned proposal, shared by one-stage original MH and DA.

This final workflow accepts saved observations and frozen GP arrays only for
proposal construction. Abandoned native-fit/EM development artifacts are not
read. Fresh native caches isolate the retained target evaluations.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import time
import numpy as np
from bcc_case import HERE,EXE,config
from run_bcc import load_problem,verify_frozen_proposal
from production_common import (NativeTarget,StudentMixture,build_gp_proposal,save_json,
    independence_sample,diagnostic_summaries,corrected_chains)
import production_common as common


class FixedGPInformation:
    def __init__(self,base,information):self.base=base;self.case=base.case;self.information=information
    def __getattr__(self,name):return getattr(self.base,name)
    def summaries(self,z,p):return [{'name':k,'information':np.asarray(v)} for k,v in self.information.items()]


def observed_target(noise_seed,mode):
    directory=HERE/f'observation_{noise_seed}';a=np.load(directory/'observations.npz')
    meta=json.loads((directory/'observation_manifest.json').read_text())
    observations={'values':a['values'],'covariance':a['covariance'],'generating_responses':a['generating_responses'],'slices':meta['slices']}
    return NativeTarget(config()['case'],EXE,HERE/'final_native_cache'/f'{mode}_{noise_seed}',
                        observation_seed=noise_seed,observations=observations)


def build(noise_seed):
    target=observed_target(noise_seed,'proposal_only');problem=load_problem(target,HERE/f'designs_{noise_seed}'/'seed17_conditional')
    directory=HERE/f'GP_learned_proposal_{noise_seed}';directory.mkdir(exist_ok=True)
    proposal,report=build_gp_proposal(problem,directory,seed=noise_seed+6201,centres=512,pilot_size=8192,final_population=65536)
    assert not target.runner.events and not target.requests
    seal_path=directory/'GP_only_sealing_summary.json'
    if seal_path.exists():return proposal,report,json.loads(seal_path.read_text())
    started=time.perf_counter();cpu0=time.process_time()
    density=verify_frozen_proposal(proposal,directory,seed=noise_seed+6202)
    fixed=FixedGPInformation(problem,report['conditional_information']);chains=[[] for _ in range(4)];states=[None]*4;stats=[]
    rng=np.random.default_rng(noise_seed+6203);starts=[]
    while len(starts)<4:starts.extend([z for z in proposal.sample(16,rng) if problem.space.valid(z)][:4-len(starts)])
    for extension in range(8):
        def one(j):
            initial=starts[j] if not chains[j] else chains[j][-1][-1]
            return independence_sample(problem.loglike,problem.loglike,proposal,initial,steps=500,
                seed=noise_seed+6204+j*100000+extension*7919,mode='mh',state=states[j],
                rw_covariance=np.asarray(report['rw_covariance']),independence_probability=report['independence_probability'])
        with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(one,range(4)))
        for j,r in enumerate(result):chains[j].append(r['samples']);states[j]=r['state'];stats.append({'chain':j,'extension':extension+1,'accepted':r['accepted']})
        full=np.asarray([np.concatenate(c) for c in chains]);retained=full[:,200:];diag=diagnostic_summaries(fixed,retained)
        save_json(directory/'GP_only_probe_progress.json',{'steps_per_chain':full.shape[1],'diagnostics':diag,'stats':stats,'native_calls':0})
        print('GP-only proposal probe',noise_seed,full.shape[1],diag['rhat_max'],diag['ess_min'],flush=True)
        if diag['converged']:break
    if not diag['converged']:raise RuntimeError('GP-only known-q probe did not qualify; do not begin fresh native sampling')
    assert not target.runner.events and not target.requests
    np.savez_compressed(directory/'GP_only_probe_chains.npz',unit_chains=full,burn=np.array(200))
    seal={'qualified':True,'native_calls':0,'GP_target_probe_diagnostics':diag,'GP_target_probe_steps_per_chain':full.shape[1],
        'GP_target_probe_stats':stats,'density_check':density,'python_cpu_seconds':time.process_time()-cpu0,
        'wall_seconds':time.perf_counter()-started,'GP_training_dependency':str(HERE/f'designs_{noise_seed}'/'seed17_conditional'),
        'proposal_file_sha256':hashlib.sha256((directory/'frozen_GP_learned_proposal.json').read_bytes()).hexdigest(),
        'policy':'GP-only construction, validation and probe; no native target, generating point, native warmup or reference population used. Same sealed q/RWcov and build cost for DA and direct original MH.'}
    save_json(seal_path,seal)
    return proposal,report,seal


def sample(noise_seed,mode):
    proposal,report,seal=build(noise_seed)
    target=observed_target(noise_seed,mode);problem=load_problem(target,HERE/f'designs_{noise_seed}'/'seed17_conditional')
    fixed=FixedGPInformation(problem,report['conditional_information']);directory=HERE/f'{mode}_{noise_seed}';directory.mkdir(exist_ok=True)
    dependencies={'proposal_kind':'GP_only','uses_AL_GP':True,'mode':mode,'observation_seed':noise_seed,
        'GP_training_directory':str(HERE/f'designs_{noise_seed}'/'seed17_conditional'),
        'GP_proposal_directory':str(HERE/f'GP_learned_proposal_{noise_seed}'),
        'GP_proposal_build_python_cpu_seconds':report['python_cpu_seconds']+seal['python_cpu_seconds'],
        'GP_proposal_build_wall_seconds':report['wall_seconds']+seal['wall_seconds'],
        'retained_native_cache':str(target.runner.cache),'native_fits_or_reference_covariance_used':False,
        'conditional_information_source':'Fixed GP-only posterior average of conditional response information from own AL training; diagnostics evaluate actual original-target chain states.',
        'deployment_cost_policy':'Union own AL training history keys and fresh retained original-target history keys; same GP training/proposal cost for MH and DA. Abandoned unrelated native-proposal development appears only in full-study ledger.'}
    source_files=[Path(__file__),Path(common.__file__),HERE/'run_bcc.py',HERE/'bcc_case.py']
    source_files += list((HERE.parents[3]/'VPSC-GUI-main'/'src'/'vpsc_opt').glob('*.py'))
    snapshot=directory/'protocol_source_snapshot';snapshot.mkdir(exist_ok=True);hashes={}
    for path in source_files:
        content=path.read_bytes();digest=hashlib.sha256(content).hexdigest();hashes[str(path)]=digest
        dest=snapshot/(digest[:16]+'_'+path.name)
        if not dest.exists():dest.write_bytes(content)
    dependencies['source_sha256']=hashes;dependencies['source_snapshot_directory']=str(snapshot)
    dependencies['retained_cache_empty_before_start']=not any(target.runner.cache.glob('*.json'))
    if not dependencies['retained_cache_empty_before_start']:raise RuntimeError('Fresh final retained cache is not empty; inspect/continue existing run instead of overwriting it')
    save_json(directory/'final_sampling_dependencies.json',dependencies)
    save_json(directory/'diagnostic_information.json',{'information':report['conditional_information'],'source':dependencies['conditional_information_source']})
    return corrected_chains(target,fixed,proposal,directory,seed=noise_seed*100+(12 if mode=='da' else 13),mode=mode,
        batch_steps=500,burn=200,max_extensions=24,screen_kind='marginal',workers=4,
        rw_covariance=np.asarray(report['rw_covariance']),independence_probability=report['independence_probability'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','sample']);p.add_argument('--noise-seed',type=int,default=20261116);p.add_argument('--mode',choices=['da','mh'],default='da');a=p.parse_args()
    if a.stage=='build':build(a.noise_seed)
    else:sample(a.noise_seed,a.mode)
