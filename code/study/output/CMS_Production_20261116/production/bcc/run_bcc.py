"""Reproducible BCC6 formal native production orchestration.

All inputs/proposals are derived from observations, fixed prior bounds, or
independent original-likelihood pilots. Prescribed generating values occur
only in NativeTarget's observation generation and labelled posthoc audits.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp

from bcc_case import HERE, ROOT, EXE, config
sys.path.insert(0,str(ROOT/'output/CMS_Production_20261116/reproducibility'))
from production_common import (NativeTarget, StudentMixture, adapt_importance_proposal,
    importance_reference, importance_weights, weighted_summary, train_strategy,
    corrected_chains, posterior_metrics, save_json)
from vpsc_opt.campaign import ActiveProblem
from vpsc_opt.gp import BlockGP
from vpsc_opt.space import finite_difference
from vpsc_opt.diagnostics import conditional_information
import production_common as common

SEEDS=[17,29,43,61,89]
STRATEGIES=['conditional','density','joint','space_filling']


def qualified_metrics(problem,reference):
    """Check both normalisers on independent halves before endorsing KL."""
    result=posterior_metrics(problem,reference);n=len(reference['z']);halves=[]
    for sl in [slice(0,n//2),slice(n//2,n)]:
        z=reference['z'][sl];lp=reference['logp'][sl];lq=reference['logq'][sl]
        approximate=common._surrogate_log_batch(problem,z)
        pw,pe,pz=importance_weights(lp,lq);qw,qe,qz=importance_weights(approximate,lq)
        ok=np.isfinite(lp)&np.isfinite(approximate)
        f=float(np.sum(pw[ok]*(lp[ok]-approximate[ok]))+qz-pz)
        r=float(np.sum(qw[ok]*(approximate[ok]-lp[ok]))+pz-qz)
        halves.append({'native_ess':pe,'surrogate_ess':qe,'logZ_native':pz,'logZ_surrogate':qz,
                       'KL_native_to_GPmean':f,'KL_GPmean_to_native':r})
    delta=abs(halves[0]['logZ_surrogate']-halves[1]['logZ_surrogate'])
    result.update(independent_half_estimates=halves,GPmean_logZ_half_difference=delta)
    result['KL_reliable']=bool(result['KL_reliable'] and min(x['surrogate_ess'] for x in halves)>=400/3 and delta<.2)
    result['KL_qualification']='Each target combined IS ESS>=400; each independent surrogate half ESS>=400/3; surrogate logZ half difference<0.2; native reference separately qualified.'
    return result


common.posterior_metrics=qualified_metrics


def target_for(noise_seed=20261116):
    target=NativeTarget(config()['case'],EXE,HERE/'native_cache',observation_seed=noise_seed)
    target.save_observation(HERE/f'observation_{noise_seed}')
    return target


class LockedTrainingTarget(NativeTarget):
    """Share physical-response caches across four independent design workers."""
    def __init__(self,*args,**kwargs):
        self.lock_directory=HERE/'history_locks';self.lock_directory.mkdir(exist_ok=True)
        super().__init__(*args,**kwargs)
    def evaluate(self,theta,task):
        import fcntl
        key=self.runner.cache_key(theta,task)
        with (self.lock_directory/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            return super().evaluate(theta,task)


def fit_native_proposal(target,seed,starts=3,max_nfev=18,jac_step=.01,outdir=None):
    """Shared proposal construction with parallel native Jacobian prefetch.

    The proposal is fitted to original-likelihood pilot data and then frozen.
    It never reads generating values or another reference covariance.
    """
    target.phase='reference_original_warmup' if outdir and Path(outdir).name.startswith('reference_') else 'own_deployment_original_warmup'
    event0=len(target.runner.events);started=time.perf_counter();cpu0=time.process_time()
    candidates=target.space.design(max(12,starts*4),seed)
    score=target.batch(candidates,workers=4)
    starts_z=candidates[np.argsort(score)[-starts:]]
    means=[];covariances=[];objectives=[];fits=[]
    def jac(z):
        points=[]
        for j in range(target.space.d):
            lo=z.copy();hi=z.copy();lo[j]=max(0.,z[j]-jac_step);hi[j]=min(1.,z[j]+jac_step)
            points.extend([lo,hi])
        target.batch(points,workers=4)
        return finite_difference(target.residual,z,step=jac_step,valid=target.space.valid)
    for k,z0 in enumerate(starts_z):
        fit=least_squares(target.residual,z0,jac=jac,bounds=(np.full(target.space.d,1e-5),np.full(target.space.d,1-1e-5)),
            max_nfev=max_nfev,ftol=3e-5,xtol=3e-4,gtol=3e-3)
        z=fit.x;J=jac(z);eig,U=np.linalg.eigh(J.T@J)
        c=(U*(1/np.maximum(eig,12.))[None,:])@U.T
        means.append(z);covariances.append(c);objectives.append(fit.cost)
        fits.append({'z':z,'logp':target.exact(z),'cost':fit.cost,'nfev':fit.nfev,'njev':fit.njev,
                     'success':fit.success,'jacobian_singular_values':np.linalg.svd(J,compute_uv=False),
                     'native_whitened_jacobian':J})
        print(f'BCC original warmup fit{k+1}/{starts} logp={target.exact(z):.3f} nfev={fit.nfev}',flush=True)
    order=np.argsort(objectives);means=np.asarray(means)[order];cov=np.asarray(covariances)[order]
    m=np.repeat(means,2,axis=0);c=np.empty((len(m),target.space.d,target.space.d));c[0::2]=cov*1.15;c[1::2]=cov*3.
    proposal=StudentMixture(np.tile([.7,.3],len(means)),m,c,df=7,uniform_weight=.04)
    report={'seed':seed,'algorithm':'original complete-history bounded least-squares pilot; parallel explicit finite differences',
            'jacobian_unit_step':jac_step,'fits':fits,'proposal':proposal.serialise(),'wall_seconds':time.perf_counter()-started,
            'cost':target.cost_snapshot(event0),'python_cpu_seconds':time.process_time()-cpu0,'truth_or_reference_used':False,
            'native_conditional_information':{name:conditional_information(np.asarray(fits[int(order[0])]['native_whitened_jacobian']),group)
                for name,group in target.case['groups'].items()}}
    if outdir:
        save_json(Path(outdir)/'original_proposal_warmup.json',report)
        target.save_events(Path(outdir)/'native_events.json.gz',event0)
    return proposal,report


def load_reference(noise_seed):
    directory=HERE/f'reference_{noise_seed}';a=np.load(directory/'reference_population.npz')
    summary=__import__('json').loads((directory/'reference_summary.json').read_text())
    proposal=StudentMixture.from_dict(__import__('json').loads((directory/'frozen_reference_proposal.json').read_text()))
    return {**{k:a[k] for k in a.files},'summary':summary,'proposal':proposal}


def mixture_from_own_pilots(initial,directory,seed,components=4):
    """Fit a known heavy-tailed mixture to DISCARDED native pilot populations.

    Deterministic-mixture weights account for every pilot proposal. This is
    proposal construction only; no retained reference/chain state is used.
    """
    directory=Path(directory);records=__import__('json').loads((directory/'reference_adaptation.json').read_text())
    proposals=[initial]+[StudentMixture.from_dict(r['proposal_after']) for r in records[:-1]]
    pops=[np.load(directory/f'adaptive_pilot_{i+1}.npz') for i in range(len(records))]
    z=np.vstack([a['z'] for a in pops]);lp=np.concatenate([a['logp'] for a in pops]);sizes=np.asarray([len(a['z']) for a in pops],float)
    lq=logsumexp(np.asarray([q.logpdf(z)+np.log(n/sizes.sum()) for q,n in zip(proposals,sizes)]),axis=0)
    w,ess,logz=importance_weights(lp,lq);keep=w>1e-14;x=z[keep];ww=w[keep];ww/=ww.sum()
    center=ww@x;global_cov=(x-center).T@(ww[:,None]*(x-center))+np.eye(initial.d)*1e-6
    rng=np.random.default_rng(seed);means=[x[rng.choice(len(x),p=ww)]]
    for k in range(1,components):
        dist=np.min(np.asarray([np.sum((x-m)**2/np.maximum(np.diag(global_cov),1e-6),axis=1) for m in means]),axis=0)
        prob=ww*dist;means.append(x[rng.choice(len(x),p=prob/prob.sum())])
    means=np.asarray(means);cov=np.repeat(global_cov[None],components,axis=0);weights=np.full(components,1/components)
    for iteration in range(50):
        ll=[]
        for k in range(components):
            r=x-means[k];inv=np.linalg.inv(cov[k]);sign,logdet=np.linalg.slogdet(cov[k]);assert sign>0
            ll.append(np.log(weights[k])-.5*(initial.d*np.log(2*np.pi)+logdet+np.einsum('ni,ij,nj->n',r,inv,r)))
        ll=np.asarray(ll).T;resp=np.exp(ll-logsumexp(ll,axis=1)[:,None]);rw=ww[:,None]*resp;mass=np.maximum(rw.sum(axis=0),1e-8)
        weights=mass/mass.sum();means=rw.T@x/mass[:,None]
        for k in range(components):
            r=x-means[k];emp=r.T@(rw[:,k,None]*r)/mass[k]
            cov[k]=.92*emp+.08*global_cov+np.eye(initial.d)*2e-6
    proposal=StudentMixture(np.r_[.85*weights,.15*initial.weights/initial.weights.sum()],
        np.vstack([means,initial.means]),np.concatenate([cov*1.1,initial.covariances]),df=7,uniform_weight=.03)
    save_json(directory/'native_pilot_mixture_fit.json',{'seed':seed,'pilot_population_size':len(z),'pilot_DM_ESS':ess,
        'pilot_DM_logZ':logz,'mixture_components_fitted':components,'proposal':proposal.serialise(),
        'source':'Discarded own original-likelihood pilot populations; full known deterministic-mixture denominator; weighted Gaussian EM then Student7 heavy-tail expansion and original components/uniform safeguard.',
        'truth_reference_retained_states_used':False})
    np.savez_compressed(directory/'native_pilot_DM_weights.npz',z=z,logp=lp,mixture_logq=lq,weights=w)
    return proposal


def verify_frozen_proposal(proposal,directory,seed=8661):
    from scipy.stats import multivariate_t
    cpu0=time.process_time();wall0=time.perf_counter()
    rng=np.random.default_rng(seed);x=np.vstack([proposal.sample(1000,rng),rng.random((1000,proposal.d))]);terms=[]
    for weight,mean,covariance in zip(proposal.weights,proposal.means,proposal.covariances):
        terms.append(np.log(weight)+multivariate_t.logpdf(x,loc=mean,shape=covariance,df=proposal.df))
    terms.append(np.where(np.all((x>=0)&(x<=1),axis=1),np.log(proposal.uniform_weight),-np.inf))
    error=float(np.max(abs(proposal.logpdf(x)-logsumexp(terms,axis=0))));assert error<1e-8
    samples=proposal.sample(50000,rng);empirical=np.mean(np.all((samples>=0)&(samples<=1),axis=1));u=rng.random((50000,proposal.d));density=np.exp(proposal.logpdf(u));integral=float(np.mean(density))
    se=float(np.sqrt(np.var(density,ddof=1)/len(density)+empirical*(1-empirical)/len(samples)))
    assert abs(empirical-integral)<4*se
    result={'passed':True,'scipy_logpdf_max_abs_difference':error,'component_weights':proposal.weights,
        'uniform_weight':proposal.uniform_weight,'weights_total':float(proposal.weights.sum()+proposal.uniform_weight),
        'normalisation':'Each full-space Student component analytically integrates1; the unit-box uniform integrates1; mixture weights sum1.',
        'sampled_prior_box_mass':float(empirical),'uniform_quadrature_prior_box_mass':integral,'combined_MCSE':se,
        'seed':seed,'minimum_component_eigenvalue':float(min(np.linalg.eigvalsh(c)[0] for c in proposal.covariances)),
        'used_to_adapt_retained_sampler':False,'python_cpu_seconds':time.process_time()-cpu0,'wall_seconds':time.perf_counter()-wall0}
    save_json(Path(directory)/'frozen_proposal_density_check.json',result)
    return result


def reference(noise_seed,batch_size=2048):
    target=target_for(noise_seed);directory=HERE/f'reference_{noise_seed}';directory.mkdir(exist_ok=True)
    if (directory/'reference_summary.json').exists():
        saved=__import__('json').loads((directory/'reference_summary.json').read_text())
        if saved['status']=='complete':return load_reference(noise_seed)
    started=time.perf_counter();event0=len(target.runner.events)
    warm=directory/'original_proposal_warmup.json'
    if warm.exists():
        report=__import__('json').loads(warm.read_text());proposal=StudentMixture.from_dict(report['proposal'])
    else:proposal,report=fit_native_proposal(target,noise_seed+801,starts=3,max_nfev=18,outdir=directory)
    frozen=directory/'adapted_proposal.json'
    if frozen.exists():proposal=StudentMixture.from_dict(__import__('json').loads(frozen.read_text()))
    else:
        adapt_start=len(target.runner.events)
        proposal,adapt=adapt_importance_proposal(target,proposal,noise_seed+902,populations=3,population_size=512,workers=4,outdir=directory)
        save_json(frozen,proposal.serialise())
        save_json(directory/'reference_adaptation_cost.json',target.cost_snapshot(adapt_start))
    ref=importance_reference(target,proposal,directory,seed=noise_seed*100+1,batch_size=batch_size,min_ess=400,batches=2,workers=4,max_batches=16)
    save_json(directory/'reference_total_cost.json',{'warmup':report['cost'],'final_batches':ref['summary']['cost'],
        'this_invocation':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-started,
        'scope':'Native validation reference, including independent original-likelihood warmup/adaptation; excluded from deployment cost.'})
    # Three reference-supported representative states, selected posthoc only.
    s=weighted_summary(ref['z'],ref['weights']);valid=ref['weights']>0;z=ref['z'][valid];w=ref['weights'][valid]
    distances=np.sum((z-s['quantiles'][1])**2/np.maximum(np.diag(s['covariance']),1e-10),axis=1)
    median=z[np.argmin(distances)]
    ordered=np.argsort(z[:,2]);cw=np.cumsum(w[ordered]);rho_low=z[ordered[np.searchsorted(cw,.1)]];rho_high=z[ordered[min(np.searchsorted(cw,.9),len(ordered)-1)]]
    np.savez_compressed(HERE/f'posterior_representatives_{noise_seed}.npz',posterior_median_representative=median,
                        posterior_rho10_representative=rho_low,posterior_rho90_representative=rho_high)
    return ref


def load_problem(target,directory,epoch=24):
    gps={}
    for task in target.tasks:
        a=np.load(Path(directory)/f'query_{epoch:02d}_{task["name"]}_gp.npz')
        gps[task['name']]=BlockGP(length_scale=a['length_scale'],nugget=float(a['nugget'])).fit(a['x'],a['y'],output_cov=a['output_covariance'],optimise=False)
    case=config()['case']
    if 'joint' in str(directory):case['groups']={'joint':list(range(target.space.d))}
    return ActiveProblem(case,target.obs,gps,target.slices)


def strategy_job(job):
    noise_seed,seed,strategy=job
    target=LockedTrainingTarget(config()['case'],EXE,HERE/'native_cache',observation_seed=noise_seed)
    ref=load_reference(noise_seed);directory=HERE/f'designs_{noise_seed}'/f'seed{seed}_{strategy}'
    train_strategy(target,directory,strategy,seed,pilot=28,active=24,posterior_states=32,
                   surrogate_steps=160,candidate_count=64,workers=1,reference=ref)
    return str(directory)


def strategies(noise_seed,seeds=SEEDS,strategies=STRATEGIES):
    target=target_for(noise_seed);jobs=[]
    for seed in seeds:
        for strategy in strategies:
            directory=HERE/f'designs_{noise_seed}'/f'seed{seed}_{strategy}'
            if (directory/'training_summary.json').exists():continue
            jobs.append((noise_seed,seed,strategy))
    if len(jobs)==1:strategy_job(jobs[0])
    elif jobs:
        # Each independent design uses one native worker; total native capacity4.
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(strategy_job,jobs))


def sampling(noise_seed,mode='da'):
    target=target_for(noise_seed);directory=HERE/f'{mode}_{noise_seed}';directory.mkdir(exist_ok=True)
    problem=load_problem(target,HERE/f'designs_{noise_seed}'/'seed17_conditional') if mode=='da' else None
    warm=directory/'original_proposal_warmup.json'
    if warm.exists():
        report=__import__('json').loads(warm.read_text());proposal=StudentMixture.from_dict(report['proposal'])
    else:
        # Independent own startup for each method; no reference proposal reused.
        proposal,report=fit_native_proposal(target,noise_seed+(4021 if mode=='da' else 5021),starts=2,max_nfev=14,outdir=directory)
    frozen=directory/'deploy_proposal.json'
    if frozen.exists():proposal=StudentMixture.from_dict(__import__('json').loads(frozen.read_text()))
    else:
        # These are independently costed native warmup populations for deployment,
        # not validation-reference populations or covariances.
        event0=len(target.runner.events);request0=len(target.requests);cpu0=time.process_time();wall0=time.perf_counter()
        initial_proposal=proposal
        proposal,adapt=adapt_importance_proposal(target,proposal,noise_seed+(4022 if mode=='da' else 5022),populations=2,population_size=384,workers=4,outdir=directory/'own_startup_adaptation')
        proposal=mixture_from_own_pilots(initial_proposal,directory/'own_startup_adaptation',noise_seed+(4023 if mode=='da' else 5023))
        for request in target.requests[request0:]:request['phase']='own_deployment_adaptive_pilot_'+mode
        target.save_events(directory/'own_startup_adaptation'/'native_events.json.gz',event0)
        save_json(frozen,proposal.serialise());save_json(directory/'own_startup_adaptation_cost.json',{
            **target.cost_snapshot(event0),'python_cpu_seconds':time.process_time()-cpu0,'wall_seconds':time.perf_counter()-wall0})
    class NativeDiagnosticProblem:
        """Use own-startup original-response information for fixed diagnostics."""
        def __init__(self,base,case,information):self.base=base;self.case=case;self.information=information
        def __getattr__(self,name):return getattr(self.base,name)
        def summaries(self,z,p):
            return [{'name':name,'information':np.asarray(matrix)} for name,matrix in self.information.items()]
    problem=NativeDiagnosticProblem(problem,target.case,report['native_conditional_information'])
    save_json(directory/'diagnostic_information.json',{'information':report['native_conditional_information'],
        'source':'Original-response Jacobian at the best independently fitted own-startup state; fixed before retained chains; no reference population or AL surrogate covariance used.'})
    verify_frozen_proposal(proposal,directory)
    rw_path=directory/'rw_proposal.json'
    if rw_path.exists():rw=__import__('json').loads(rw_path.read_text())
    else:
        own=np.load(directory/'own_startup_adaptation'/'native_pilot_DM_weights.npz');s=weighted_summary(own['z'],own['weights'])
        rw={'rw_covariance':np.asarray(s['covariance'])*(.25*2.38**2/target.space.d)+np.eye(target.space.d)*1e-6,
            'independence_probability':.5,
            'definition':'0.25*(2.38^2/d)*own-native-pilot weighted covariance + 1e-6 I in affine unit coordinates',
            'source':str(directory/'own_startup_adaptation'/'native_pilot_DM_weights.npz'),
            'reference_truth_used':False,'frozen_before_retained_sampling':True}
        save_json(rw_path,rw)
    return corrected_chains(target,problem,proposal,directory,seed=noise_seed*100+(2 if mode=='da' else 3),mode=mode,
                            batch_steps=500,burn=200,max_extensions=24,screen_kind='marginal',workers=4,
                            rw_covariance=np.asarray(rw['rw_covariance']),independence_probability=rw['independence_probability'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['reference','strategies','sampling']);p.add_argument('--noise-seed',type=int,default=20261116)
    p.add_argument('--batch-size',type=int,default=2048);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--strategies',nargs='+',default=STRATEGIES);p.add_argument('--mode',choices=['da','mh'],default='da')
    args=p.parse_args()
    if args.stage=='reference':reference(args.noise_seed,args.batch_size)
    elif args.stage=='strategies':strategies(args.noise_seed,args.seeds,args.strategies)
    else:sampling(args.noise_seed,args.mode)
