#!/usr/bin/env python3
"""Formal FCC3 complete-history production study; only new output is modified."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,copy,json,time,argparse
HERE=Path(__file__).resolve().parent
COMMON=HERE.parents[1]/'reproducibility';sys.path.insert(0,str(COMMON))
from production_common import *
from vpsc_opt.profiles import progressive_config

EXE=REPO/'output/CMS_Manuscript_Style_20261116/tools/vpsc8_macos_arm64/vpsc8'

def config():
    c=progressive_config('fcc','smoke',str(EXE),grains=64)
    c['case']['strain_steps']=30;c['case']['stress_samples']=21;c['case']['stress_noise']=.16
    c['case']['groups']={'strength':[0],'hardening':[1,2]}
    c['pilot']=16;c['active']=12
    return c

def make_target(seed=20261116):
    c=config();t=NativeTarget(c['case'],EXE,HERE/'native_cache',observation_seed=seed)
    t.save_observation(HERE/f'noise_{seed}')
    return t

def load_reference(path):
    a=dict(np.load(path/'reference_population.npz'));a['summary']=json.loads((path/'reference_summary.json').read_text());return a

def load_problem(target,path):
    c=copy.deepcopy(target.case);gps={}
    for task in target.tasks:
        a=np.load(path/f'query_12_{task["name"]}_gp.npz')
        gp=BlockGP(length_scale=a['length_scale'],nugget=float(a['nugget'])).fit(a['x'],a['y'],output_cov=a['output_covariance'],optimise=False)
        gps[task['name']]=gp
    return ActiveProblem(c,target.obs,gps,target.slices)

def warmup(target,path,seed):
    p=path/'original_proposal_warmup.json'
    if p.exists():return StudentMixture.from_dict(json.loads(p.read_text())['proposal']),json.loads(p.read_text())
    return fit_original_proposal(target,seed=seed,starts=3,max_nfev=24,jac_step=.006,outdir=path)

def run_reference(seed):
    target=make_target(seed);base=HERE/f'noise_{seed}';proposal,report=warmup(target,base/'deployment_warmup',seed+811)
    refdir=base/'continuous_reference'
    frozen=refdir/'frozen_reference_proposal.json'
    if frozen.exists():refproposal=StudentMixture.from_dict(json.loads(frozen.read_text()))
    else:
        refproposal,records=adapt_importance_proposal(target,proposal,seed=seed+912,populations=2,population_size=256,outdir=refdir,workers=4)
    ref=importance_reference(target,refproposal,refdir,seed=seed+1001,batch_size=1024,min_ess=400,batches=2,workers=4)
    save_json(base/'reference_cost_all.json',target.cost_snapshot())

def controls(seed,designs):
    target=make_target(seed);base=HERE/f'noise_{seed}';ref=load_reference(base/'continuous_reference') if (base/'continuous_reference'/'reference_population.npz').exists() else None
    for ds in designs:
        for strategy in ('conditional','density','joint','space_filling'):
            out=base/f'design_{ds}'/strategy
            if (out/'training_summary.json').exists():continue
            train_strategy(target,out,strategy=strategy,seed=ds,pilot=16,active=12,posterior_states=32,
                surrogate_steps=140,candidate_count=64,workers=4,reference=ref)

def sample(seed,mode):
    # Complete the independent grain-count comparison before the primary MH run.
    if seed==20261116 and mode=='mh' and not (HERE/'noise_20261116/grain128_reference/comparison.json').exists():
        from grain_robustness import run as run_grain_robustness
        run_grain_robustness()
    target=make_target(seed);base=HERE/f'noise_{seed}';proposal,wreport=warmup(target,base/'deployment_warmup',seed+811)
    adaptive=base/'deployment_adaptive_warmup/warmup_summary.json'
    if adaptive.exists():proposal=StudentMixture.from_dict(json.loads(adaptive.read_text())['proposal'])
    rw_covariance=proposal.covariances[0]/1.2*(.25*2.38**2/target.space.d)+np.eye(target.space.d)*1e-6
    save_json(base/'frozen_kernel_protocol.json',{'independence_probability':.5,'rw_covariance':rw_covariance,'covariance_source':'own independently seeded original-likelihood deployment pilot; never reference covariance'})
    problem=load_problem(target,base/'design_17'/'conditional')
    post,report=corrected_chains(target,problem,proposal,base/f'corrected_{mode}',seed=seed+2002,mode=mode,
                                batch_steps=600,burn=200,max_extensions=30,workers=4,screen_kind='marginal',
                                rw_covariance=rw_covariance,independence_probability=.5)
    ref=load_reference(base/'continuous_reference');p=np.full(post.shape[0]*post.shape[1],1/(post.shape[0]*post.shape[1]));s=weighted_summary(post.reshape(-1,3),p)
    native=weighted_summary(ref['z'],ref['weights']);sd=np.sqrt(np.diag(native['covariance']))
    save_json(base/f'corrected_{mode}'/'comparison_to_reference.json',{'summary':s,'mean_standardised':(s['mean']-native['mean'])/sd,
              'covariance_standardised_frobenius':np.linalg.norm((s['covariance']-native['covariance'])/sd[:,None]/sd[None,:]),
              'warmup_cost':wreport['cost'],'sampling':report})

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['reference','controls','mh','da']);a.add_argument('--noise',type=int,default=20261116)
    a.add_argument('--designs',type=int,nargs='*',default=[17,29,43,61,89]);args=a.parse_args()
    if args.phase=='reference':run_reference(args.noise)
    elif args.phase=='controls':controls(args.noise,args.designs)
    else:sample(args.noise,args.phase)
