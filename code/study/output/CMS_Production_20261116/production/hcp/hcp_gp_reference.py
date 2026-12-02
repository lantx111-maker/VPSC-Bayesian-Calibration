"""Cheap, independent GP-only normalisers and global posterior moments.

No original native evaluation occurs here. This validation proposal is never
given to acquisition, deployment proposals, or original-likelihood chains.
"""
from pathlib import Path
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parents[1]/'reproducibility'))
import numpy as np
from scipy.special import logsumexp
from production_common import (StudentMixture,importance_weights,weighted_summary,
                               save_json,_surrogate_log_batch)
from vpsc_opt.campaign import posterior_cloud
from vpsc_opt.space import finite_difference


def batch_loglike(problem,z):return _surrogate_log_batch(problem,z)


def qualify_gp_posterior(problem,outdir,seed=713,max_batches=48,batch_size=4096):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);begun=time.perf_counter();cpu=time.process_time()
    if (outdir/'gp_reference_population.npz').exists() and (outdir/'gp_reference_summary.json').exists():
        import json
        summary=json.loads((outdir/'gp_reference_summary.json').read_text())
        if summary['status']=='complete':
            a=np.load(outdir/'gp_reference_population.npz')
            return {k:a[k] for k in ['z','logp','logq','weights']}|{'summary':summary}
    cloud,_,modes,diag=posterior_cloud(problem,seed,steps=240,states=128)
    means=[];covariances=[]
    for mode in modes:
        J=finite_difference(lambda z:problem.predictions(z)[0,0],mode,step=1e-4,valid=problem.space.valid)
        c=np.linalg.inv(J.T@problem.observation.precision@J+8*np.eye(problem.space.d))
        means.extend([mode,mode]);covariances.extend([c,c*3.])
    proposal=StudentMixture(np.tile([.7,.3],len(modes)),means,covariances,df=7,uniform_weight=.15)
    adaptation=[]
    for epoch in range(2):
        rng=np.random.default_rng(seed+7919*(epoch+1));z=proposal.sample(2048,rng)
        lp=batch_loglike(problem,z);lq=proposal.logpdf(z);w,ess,logZ=importance_weights(lp,lq);s=weighted_summary(z,w)
        covariance=s['covariance']+.05*np.average(proposal.covariances,weights=proposal.weights,axis=0)+np.eye(problem.space.d)*1e-7
        proposal=StudentMixture(np.r_[.6,.4*proposal.weights/proposal.weights.sum()],
            np.vstack([s['mean'],proposal.means]),np.concatenate([covariance[None]*1.15,proposal.covariances]),
            df=7,uniform_weight=.1)
        adaptation.append({'population':epoch+1,'ESS':ess,'logZ':logZ})
    save_json(outdir/'frozen_gp_proposal.json',proposal.serialise())
    save_json(outdir/'gp_adaptation.json',{'seed':seed,'records':adaptation,'auxiliary_cloud':diag,
                                         'native_evaluations':0,'truth_or_native_reference_covariance_used':False})
    zz=[];ll=[];qq=[];batches=[];stable=False
    for b in range(max_batches):
        path=outdir/f'gp_batch_{b+1:02d}.npz'
        if path.exists():
            a=np.load(path);z=a['z'];lp=a['logp'];lq=a['logq']
        else:
            rng=np.random.default_rng(seed+104729*(b+10));z=proposal.sample(batch_size,rng)
            lp=batch_loglike(problem,z);lq=proposal.logpdf(z);np.savez_compressed(path,z=z,logp=lp,logq=lq)
        bw,bess,blz=importance_weights(lp,lq);zz.append(z);ll.append(lp);qq.append(lq)
        batches.append({'batch':b+1,'n':len(z),'ESS':bess,'logZ':blz})
        az=np.vstack(zz);alp=np.concatenate(ll);alq=np.concatenate(qq);w,ess,lz=importance_weights(alp,alq);s=weighted_summary(az,w)
        if b>=1:
            half=(b+1)//2*batch_size
            w1,e1,lz1=importance_weights(alp[:half],alq[:half]);w2,e2,lz2=importance_weights(alp[half:],alq[half:])
            s1=weighted_summary(az[:half],w1);s2=weighted_summary(az[half:],w2)
            error=float(np.max(abs(s1['mean']-s2['mean'])/np.sqrt(np.maximum(np.diag(s['covariance']),1e-14))))
            stable=ess>=400 and min(e1,e2)>=400/3 and abs(lz1-lz2)<.1 and error<.2
        else:e1=e2=0;lz1=lz2=np.nan;error=None
        summary={'status':'complete' if stable else 'extending','n':len(az),'ESS':ess,'logZ':lz,
            'logZ_MCSE_delta':float(np.sqrt(max((len(w)*(w@w)-1)/(len(w)-1),0.))),
            'half_ESS':[e1,e2],'half_logZ_difference':None if b==0 else abs(lz1-lz2),
            'half_mean_max_SD_discrepancy':error,'summary':s,'batches':batches,
            'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-begun,
            'native_evaluations':0,'frozen_before_final_batches':True,
            'purpose':'independent GP-only normaliser/moment validation; excluded from inference computation'}
        save_json(outdir/'gp_reference_summary.json',summary)
        if stable:break
    np.savez_compressed(outdir/'gp_reference_population.npz',z=az,logp=alp,logq=alq,weights=w)
    return {'z':az,'logp':alp,'logq':alq,'weights':w,'summary':summary}


def independent_gp_metrics(problem,native_reference,gp_reference):
    """Native→GP KL with independent qualified GP normaliser; global moments."""
    z=native_reference['z'];p=native_reference['weights'];lp=native_reference['logp'];approx=batch_loglike(problem,z)
    good=np.isfinite(lp)&np.isfinite(approx);delta=np.zeros(len(z));delta[good]=lp[good]-approx[good]
    expected=float(p@delta);N=len(p)
    influence=p*(delta-expected-1)+1/N
    native_mcse2=N/(N-1)*float(influence@influence)
    g=gp_reference['summary'];n=native_reference['summary']
    ns=weighted_summary(z,p);gs=g['summary'];sd=np.sqrt(np.maximum(np.diag(ns['covariance']),1e-14))
    reliable=g['status']=='complete' and n['status']=='complete' and g['ESS']>=400 and n['ess']>=400
    return {'forward_KL_native_to_GPmean':expected+g['logZ']-n['logZ'],
        'forward_KL_MCSE_delta':float(np.sqrt(native_mcse2+g['logZ_MCSE_delta']**2)),
        'forward_KL_reliable':reliable,'reverse_KL':'Requires independent original evaluations at qualified GP posterior states',
        'global_GP_moments_reliable':g['status']=='complete','GP_IS_ESS':g['ESS'],'native_IS_ESS':n['ess'],
        'mean_standardised':(np.asarray(gs['mean'])-ns['mean'])/sd,
        'max_abs_mean_standardised':float(np.max(abs((np.asarray(gs['mean'])-ns['mean'])/sd))),
        'quantile_standardised_max':float(np.max(abs(np.asarray(gs['quantiles'])-ns['quantiles'])/sd)),
        'covariance_standardised_frobenius':float(np.linalg.norm((np.asarray(gs['covariance'])-ns['covariance'])/sd[:,None]/sd[None,:],'fro')),
        'GP_normaliser_source':'independent frozen GP-only importance populations',
        'native_original_evaluations_added':0}


if __name__=='__main__':
    import argparse,json
    from hcp_inference import load_target
    from export_hcp import checkpoint_problem
    p=argparse.ArgumentParser();p.add_argument('--observation-seed',type=int,default=20261116)
    p.add_argument('--design-seed',type=int,default=17);p.add_argument('--epoch',type=int,default=48)
    p.add_argument('--strategy',default='conditional')
    a=p.parse_args();where=HERE/'full'/str(a.observation_seed)/'training'/f'{a.strategy}_{a.design_seed}'
    problem=checkpoint_problem(load_target(a.observation_seed),where,a.strategy,a.epoch)
    result=qualify_gp_posterior(problem,where/f'query_{a.epoch:02d}_GP_reference',
        seed=a.observation_seed+a.design_seed*100+a.epoch*10007)
    print(json.dumps({k:result['summary'][k] for k in ['status','n','ESS','logZ','logZ_MCSE_delta','wall_seconds','python_cpu_seconds']}),flush=True)

