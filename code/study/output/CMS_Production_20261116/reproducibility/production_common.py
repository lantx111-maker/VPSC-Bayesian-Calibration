"""Frozen native-target production utilities, CMS 2026-11-16.

Algorithms never inspect prescribed generating coefficients. NativeTarget uses
those coefficients solely to manufacture observations. Coordinates are affine
unit-box coordinates. Prior density is constant on the admissible domain;
normalising estimates refer to that unnormalised unit-domain prior.
"""
from __future__ import annotations
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.dont_write_bytecode=True
REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO/'VPSC-GUI-main'/'src'))
import numpy as np
from scipy.linalg import block_diag, solve_triangular, cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from scipy.special import gammaln, logsumexp
from vpsc_opt.cases import parameter_space
from vpsc_opt.campaign import ActiveProblem, observation_covariance, posterior_cloud, select_query
from vpsc_opt.diagnostics import chain_diagnostics, log_risk, weak_summary
from vpsc_opt.gp import BlockGP
from vpsc_opt.likelihood import GaussianObservation, mixture_loglike
from vpsc_opt.solver import VPSCRunner, digest_file
from vpsc_opt.space import finite_difference


def json_safe(x):
    if isinstance(x,dict): return {str(k):json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [json_safe(v) for v in x]
    if isinstance(x,np.ndarray): return json_safe(x.tolist())
    if isinstance(x,np.generic): return json_safe(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x


def save_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(json_safe(value),indent=2,ensure_ascii=False)+'\n');tmp.replace(p)


def weighted_summary(z,w):
    z=np.asarray(z);w=np.asarray(w,float);w=w/w.sum()
    mean=w@z; centered=z-mean
    qs=np.empty((3,z.shape[1]))
    for j in range(z.shape[1]):
        order=np.argsort(z[:,j]);cum=np.cumsum(w[order])-.5*w[order]
        qs[:,j]=np.interp([.025,.5,.975],cum,z[order,j])
    return {'mean':mean,'covariance':centered.T@(w[:,None]*centered),'quantiles':qs}


def importance_weights(logp,logq):
    logw=np.asarray(logp)-np.asarray(logq);normaliser=logsumexp(logw)
    if not np.isfinite(normaliser): raise ValueError('All importance weights vanish')
    w=np.exp(logw-normaliser)
    return w,float(1/(w@w)),float(normaliser-np.log(len(w)))


class StudentMixture:
    """Known full-space Student (or Gaussian) mixture plus unit-box uniform.

    Invalid-prior samples are retained with zero target weight. No unreported
    truncation or unknown truncated-Gaussian normaliser is introduced.
    """
    def __init__(self,weights,means,covariances,df=7.,uniform_weight=.05):
        self.means=np.atleast_2d(np.asarray(means,float));self.d=self.means.shape[1]
        self.covariances=np.asarray(covariances,float)
        self.df=float(df);self.uniform_weight=float(uniform_weight)
        w=np.asarray(weights,float)
        self.weights=w/w.sum()*(1-self.uniform_weight)
        if not 0<=self.uniform_weight<1 or np.any(w<=0):raise ValueError('Positive mixture weights required')
        self.factors=[np.linalg.cholesky(c) for c in self.covariances]
        self.precisions=[np.linalg.inv(c) for c in self.covariances]
        self.logdets=np.array([2*np.log(np.diag(f)).sum() for f in self.factors])
        if self.covariances.shape!=(len(w),self.d,self.d):raise ValueError('Mixture shape mismatch')
    def sample(self,n,rng):
        labels=rng.choice(len(self.weights)+1,n,p=np.r_[self.weights,self.uniform_weight])
        result=np.empty((n,self.d))
        for k in range(len(self.weights)):
            ids=np.flatnonzero(labels==k); normal=rng.normal(size=(len(ids),self.d))@self.factors[k].T
            if np.isfinite(self.df):normal/=np.sqrt(rng.chisquare(self.df,len(ids))/self.df)[:,None]
            result[ids]=normal+self.means[k]
        ids=np.flatnonzero(labels==len(self.weights));result[ids]=rng.random((len(ids),self.d))
        return result
    def logpdf(self,x):
        x=np.atleast_2d(np.asarray(x,float));terms=[]
        for k,(mu,precision,logdet) in enumerate(zip(self.means,self.precisions,self.logdets)):
            r=x-mu;delta=np.einsum('ni,ij,nj->n',r,precision,r)
            if np.isfinite(self.df):
                v=self.df;norm=gammaln((v+self.d)/2)-gammaln(v/2)-.5*(self.d*np.log(v*np.pi)+logdet)
                value=norm-.5*(v+self.d)*np.log1p(delta/v)
            else:value=-.5*(self.d*np.log(2*np.pi)+logdet+delta)
            terms.append(np.log(self.weights[k])+value)
        if self.uniform_weight:
            terms.append(np.where(np.all((x>=0)&(x<=1),axis=1),np.log(self.uniform_weight),-np.inf))
        return logsumexp(np.asarray(terms),axis=0)
    def serialise(self):
        return {'weights':self.weights/(1-self.uniform_weight),'means':self.means,'covariances':self.covariances,
                'df':self.df if np.isfinite(self.df) else 'infinity','uniform_weight':self.uniform_weight,
                'density':'full-space multivariate Student/Gaussian mixture plus unit-box uniform; outside prior has target zero'}
    @classmethod
    def from_dict(cls,d):
        return cls(d['weights'],d['means'],d['covariances'],np.inf if d['df']=='infinity' else d['df'],d['uniform_weight'])


def compress_new_run(run):
    """Losslessly gzip only generated raw outputs in this new cache directory."""
    run=Path(run)
    manifest={}
    for p in run.iterdir():
        if p.is_file() and (p.suffix.upper()=='.OUT' or p.name in ('stdout.log','stderr.log')):
            data=p.read_bytes();dest=p.with_name(p.name+'.gz')
            if not dest.exists():
                with gzip.open(dest,'wb',compresslevel=1) as f:f.write(data)
            manifest[p.name]={'original_sha256':hashlib.sha256(data).hexdigest(),
                              'gzip_sha256':digest_file(dest),'original_bytes':len(data),'compressed_bytes':dest.stat().st_size}
            p.unlink()
    if manifest:save_json(run/'raw_output_compression.json',manifest)


class NativeTarget:
    def __init__(self,case,executable,cache,observation_seed=20261116,compact=True,observations=None):
        self.case=copy.deepcopy(case);self.space=parameter_space(self.case)
        self.runner=VPSCRunner(executable,self.case,cache)
        self.requests=[];self.phase='observation_generation'
        self.tasks=[t for t in case['tasks'] if t['role']=='calibration']
        self.paths=list(dict.fromkeys(t['path'] for t in self.tasks))
        self.lookup={(t['texture_id'],t['path']):t for t in self.tasks}
        self.weights=np.asarray(case['texture_weights']);self.compact=compact
        self.slices={};offset=0;cov=[];observed=[];generated=[]
        rng=np.random.default_rng(observation_seed)
        if observations is None:
            for path in self.paths:
                task=self.lookup[(0,path)]
                # Prescribed truth is used only in data generation, here.
                y=self.evaluate(case['truth'],task)['vector']
                C=observation_covariance(case,y,task);cov.append(C);generated.extend(y)
                observed.extend(y+rng.multivariate_normal(np.zeros(len(y)),C))
                self.slices[path]=slice(offset,offset+len(y));offset+=len(y)
            self.obs=GaussianObservation(np.asarray(observed),block_diag(*cov));self.generating_responses=np.array(generated)
        else:
            self.obs=GaussianObservation(observations['values'],observations['covariance'])
            for path,(start,stop) in observations['slices'].items():self.slices[path]=slice(start,stop)
            self.generating_responses=np.asarray(observations.get('generating_responses',[]))
        self.observation_seed=observation_seed
        self.L=np.linalg.cholesky(self.obs.covariance);self._pred={};self._logs={}
        self.created=time.perf_counter();self.process_started=time.process_time()
    def evaluate(self,theta,task):
        started=time.perf_counter();key=self.runner.cache_key(theta,task)
        trace={'request_id':uuid.uuid4().hex,'phase':self.phase,'theta':np.asarray(theta,float).tolist(),
               'task':copy.deepcopy(task),'cache_key':key,'cache_existed_at_request':(self.runner.cache/(key+'.json')).exists(),
               'requested_unix_seconds':time.time()}
        try:
            r=self.runner.evaluate(theta,task)
        except Exception as exc:
            trace.update(success=False,error=str(exc),request_wall_seconds=time.perf_counter()-started)
            self.requests.append(trace)
            raise
        if self.compact and 'run_dir' in r:
            p=Path(r['run_dir'])
            if not (p/'raw_output_compression.json').exists():compress_new_run(p)
        trace.update(success=True,run_dir=r.get('run_dir'),request_wall_seconds=time.perf_counter()-started)
        self.requests.append(trace)
        return r
    def predict(self,z):
        z=np.asarray(z,float);key=z.tobytes()
        if key not in self._pred:
            theta=self.space.physical(z)
            self._pred[key]=np.array([np.concatenate([self.evaluate(theta,self.lookup[(k,p)])['vector'] for p in self.paths])
                                     for k in range(len(self.weights))])
        return self._pred[key]
    def exact(self,z):
        if not self.space.valid(z):return -np.inf
        key=np.asarray(z,dtype=float).tobytes()
        if key not in self._logs:self._logs[key]=mixture_loglike(self.obs,self.predict(z),self.weights)[0]
        return self._logs[key]
    __call__=exact
    def residual(self,z):
        if len(self.weights)!=1:raise ValueError('Least-squares warmup requires single texture')
        return solve_triangular(self.L,self.predict(z)[0]-self.obs.values,lower=True)
    def batch(self,z,workers=4):
        with ThreadPoolExecutor(max_workers=workers) as pool:return np.asarray(list(pool.map(self.exact,np.asarray(z))))
    def cost_snapshot(self,start=0):
        ev=self.runner.events[start:]
        actual=sum(e.get('cost_seconds',0.) for e in ev)
        cold=sum(e.get('historical_cpu_seconds',e.get('cost_seconds',0.)) for e in ev)
        return {'history_requests':len(ev),'native_histories':sum(not e.get('cached',False) for e in ev),
                'cached_histories':sum(e.get('cached',False) for e in ev),'native_cost_seconds_actual':actual,
                'native_cost_seconds_cold':cold,'native_wall_seconds_actual':sum(e.get('wall_seconds',0.) for e in ev),
                'native_wall_seconds_cold':sum(e.get('historical_wall_seconds',e.get('wall_seconds',0.)) for e in ev),
                'cpu_time_measured':all(e.get('cpu_time_measured',True) for e in ev)}
    def save_events(self,path,start=0):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wt',encoding='utf-8') as f:json.dump(json_safe(self.runner.events[start:]),f)
        request_path=path.with_name(path.name.replace('events','requests'))
        with gzip.open(request_path,'wt',encoding='utf-8') as f:json.dump(json_safe(self.requests),f)
    def save_observation(self,outdir):
        outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(outdir/'observations.npz',values=self.obs.values,covariance=self.obs.covariance,
                            generating_responses=self.generating_responses)
        save_json(outdir/'case.json',self.case)
        save_json(outdir/'observation_manifest.json',{'seed':self.observation_seed,'slices':{k:[s.start,s.stop] for k,s in self.slices.items()},
                  'executable_sha256':self.runner.executable_hash,'adapter_sha256':self.runner.adapter_hash,'templates_sha256':self.runner.templates,
                  'physical_error_covariance':'sigma_MPa^2 [exp(-|strain_i-strain_j|/0.02)+0.25^2 delta_ij] for stress; independent texture/twin blocks',
                  'generating_coefficients_used_by_inference':False})


def fit_original_proposal(target,seed=811,starts=3,max_nfev=40,jac_step=.006,initial=None,outdir=None):
    """Data-only bounded original-likelihood least-squares warmup, then freeze.

    The generating coefficients and reference-population covariance are never
    read. Explicit unit-coordinate differences exceed native output rounding.
    """
    start_event=len(target.runner.events);started=time.perf_counter();cpu=time.process_time();rng=np.random.default_rng(seed)
    target.phase='deployment_original_warmup'
    candidates=target.space.design(max(starts*3,8),seed)
    if initial is not None:candidates=np.vstack([np.atleast_2d(initial),candidates])
    score=target.batch(candidates,workers=min(4,len(candidates)))
    starts_z=candidates[np.argsort(score)[-starts:]]
    fits=[];means=[];cov=[];objectives=[]
    for z0 in starts_z:
        def jac(z):return finite_difference(target.residual,z,step=jac_step,valid=target.space.valid)
        fit=least_squares(target.residual,z0,jac=jac,bounds=(np.full(target.space.d,1e-5),np.full(target.space.d,1-1e-5)),
                          max_nfev=max_nfev,ftol=3e-5,xtol=3e-4,gtol=3e-3)
        z=fit.x;J=jac(z);precision=J.T@J
        eig,U=np.linalg.eigh((precision+precision.T)/2)
        # Weak directions remain broad; finite prior box supplies the bound.
        c=(U*(1/np.maximum(eig,12.))[None,:])@U.T
        means.append(z);cov.append(c);objectives.append(fit.cost)
        fits.append({'z':z,'logp':target.exact(z),'cost':fit.cost,'nfev':fit.nfev,'njev':fit.njev,
                     'success':fit.success,'jacobian_singular_values':np.linalg.svd(J,compute_uv=False)})
    order=np.argsort(objectives);means=np.asarray(means)[order];cov=np.asarray(cov)[order]
    # Include multiple warmup modes and one overdispersed component at each.
    m=np.repeat(means,2,axis=0);c=np.empty((len(m),target.space.d,target.space.d))
    c[0::2]=cov*1.15;c[1::2]=cov*3.
    weights=np.tile([.7,.3],len(means));proposal=StudentMixture(weights,m,c,df=7,uniform_weight=.04)
    report={'seed':seed,'algorithm':'original complete-history bounded least-squares warmup; explicit finite-difference Jacobian',
            'jacobian_unit_step':jac_step,'fits':fits,'proposal':proposal.serialise(),'seconds':time.perf_counter()-started,
            'python_cpu_seconds':time.process_time()-cpu,
            'cost':target.cost_snapshot(start_event),'truth_or_reference_used':False}
    if outdir is not None:
        save_json(Path(outdir)/'original_proposal_warmup.json',report)
        target.save_events(Path(outdir)/'native_events.json.gz',start_event)
    return proposal,report


def adapt_importance_proposal(target,proposal,seed=912,populations=2,population_size=256,workers=4,outdir=None,purpose='reference'):
    """Independent original-likelihood pilots; discarded before frozen draws.

    Reference and deployed inference use separately seeded, isolated pilots.
    The purpose flag changes only provenance labels, never the computation.
    """
    rng=np.random.default_rng(seed);records=[];base=proposal
    target.phase=purpose+'_adaptive_pilot'
    for epoch in range(populations):
        event0=len(target.runner.events);t0=time.perf_counter()
        z=base.sample(population_size,rng);lp=target.batch(z,workers);lq=base.logpdf(z)
        w,ess,logz=importance_weights(lp,lq);s=weighted_summary(z,w)
        # Full-rank regularised weighted covariance; retains original components
        # so local adaptation does not erase pilot-discovered modes.
        covariance=s['covariance']+np.eye(target.space.d)*2e-5
        means=np.vstack([s['mean'],base.means]);covariances=np.concatenate([covariance[None]*1.2,base.covariances])
        weights=np.r_[.65,.35*base.weights/base.weights.sum()]
        base=StudentMixture(weights,means,covariances,df=7,uniform_weight=.025)
        records.append({'population':epoch+1,'n':population_size,'ess':ess,'logZ':logz,'mean':s['mean'],'purpose':purpose,
                        'proposal_after':base.serialise(),'cost':target.cost_snapshot(event0),'seconds':time.perf_counter()-t0})
        if outdir is not None:
            Path(outdir).mkdir(parents=True,exist_ok=True)
            np.savez_compressed(Path(outdir)/f'adaptive_pilot_{epoch+1}.npz',z=z,logp=lp,logq=lq,weights=w)
            save_json(Path(outdir)/'reference_adaptation.json',records)
    return base,records


def importance_reference(target,proposal,outdir,seed=2026111601,batch_size=1024,min_ess=400,batches=2,workers=4,max_batches=12):
    """Independent batches from one frozen, known continuous proposal.

    Stability is checked between independent batches. Increase population until
    combined ESS and independent means/normaliser stability pass; all batches
    including unsuccessful early batches are retained in final estimates.
    """
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);start_event=len(target.runner.events);started=time.perf_counter()
    target.phase='reference_frozen_final'
    save_json(outdir/'frozen_reference_proposal.json',proposal.serialise())
    allz=[];alllp=[];alllq=[];reports=[];stable=False
    for b in range(max_batches):
        batch_event0=len(target.runner.events);batch_started=time.perf_counter()
        path=outdir/f'batch_{b+1:02d}.npz'
        if path.exists():
            a=np.load(path);z=a['z'];lp=a['logp'];lq=a['logq']
        else:
            rng=np.random.default_rng(seed+104729*b);z=proposal.sample(batch_size,rng)
            lp=target.batch(z,workers);lq=proposal.logpdf(z)
            np.savez_compressed(path,z=z,logp=lp,logq=lq)
            save_json(outdir/f'batch_{b+1:02d}_creation_cost.json',{'cost':target.cost_snapshot(batch_event0),'seconds':time.perf_counter()-batch_started})
        creation_path=outdir/f'batch_{b+1:02d}_creation_cost.json'
        batch_creation=json.loads(creation_path.read_text()) if creation_path.exists() else {'cost':None,'seconds':None}
        w,ess,logz=importance_weights(lp,lq);s=weighted_summary(z,w)
        report={'batch':b+1,'seed':seed+104729*b,'n':len(z),'ess':ess,'logZ':logz,'mean':s['mean'],'covariance':s['covariance'],'creation':batch_creation}
        reports.append(report);allz.append(z);alllp.append(lp);alllq.append(lq)
        az=np.vstack(allz);alp=np.concatenate(alllp);alq=np.concatenate(alllq)
        aw,aess,alogz=importance_weights(alp,alq);ss=weighted_summary(az,aw)
        if len(reports)>=batches:
            # Compare independent aggregate halves (never draw thinning).
            k=len(reports)//2;nfirst=sum(len(x) for x in allz[:k])
            w1,e1,lz1=importance_weights(alp[:nfirst],alq[:nfirst]);w2,e2,lz2=importance_weights(alp[nfirst:],alq[nfirst:])
            s1=weighted_summary(az[:nfirst],w1);s2=weighted_summary(az[nfirst:],w2)
            sd=np.sqrt(np.maximum(np.diag(ss['covariance']),1e-14))
            discrepancy=float(np.max(abs(s1['mean']-s2['mean'])/sd))
            half_covariance_discrepancy=float(np.linalg.norm((s1['covariance']-s2['covariance'])/sd[:,None]/sd[None,:],'fro'))
            half_quantile_discrepancy=abs(s1['quantiles']-s2['quantiles'])/sd
            stable=bool(aess>=min_ess and min(e1,e2)>=min_ess/3 and discrepancy<.2 and abs(lz1-lz2)<.2)
        else:discrepancy=None;lz1=lz2=None;e1=e2=0;half_covariance_discrepancy=None;half_quantile_discrepancy=None
        summary={'status':'complete' if stable else 'extending','n':len(az),'ess':aess,'logZ':alogz,
                 'independent_half_mean_discrepancy_sigma':discrepancy,'independent_half_logZ_difference':None if lz1 is None else abs(lz1-lz2),
                 'independent_half_ess':[e1,e2],
                 'independent_half_covariance_standardised_frobenius':half_covariance_discrepancy,
                 'independent_half_quantile_standardised':half_quantile_discrepancy,
                 'logZ_MCSE_delta':float(np.sqrt(max((len(aw)*np.sum(aw**2)-1)/(len(aw)-1),0.))),
                 'mean_MCSE_delta':np.sqrt(len(aw)/(len(aw)-1)*np.sum(aw[:,None]**2*(az-ss['mean'])**2,axis=0)),
                 'weighted_summary':ss,'batches':reports,'cost':target.cost_snapshot(start_event),
                 'seconds':time.perf_counter()-started,'proposal_frozen_before_final_batches':True,'reference_cost_separate':True}
        save_json(outdir/'reference_summary.json',summary)
        target.save_events(outdir/'native_events.json.gz',start_event)
        print(f'reference batch {b+1}: n={len(az)} ESS={aess:.1f} stable={stable}',flush=True)
        if stable:break
    np.savez_compressed(outdir/'reference_population.npz',z=az,logp=alp,logq=alq,weights=aw)
    if not stable:raise RuntimeError(f'Original-likelihood reference has not met stability: {outdir}')
    return {'z':az,'logp':alp,'logq':alq,'weights':aw,'summary':summary,'proposal':proposal}


def _surrogate_log_batch(problem,z):
    z=np.asarray(z);predictions=problem.predictions(z);r=problem.observation.values[None,None,:]-predictions
    q=np.einsum('nki,ij,nkj->nk',r,problem.observation.precision,r)
    lp=logsumexp(-.5*q+problem.observation.normalisation+np.log(problem.weights)[None,:],axis=1)
    valid=np.asarray([problem.space.valid(a) for a in z]);lp[~valid]=-np.inf
    return lp


def budget_latin_hypercube(space,active,design_seed):
    """One fixed budget-sized design, paired independently of observation noise."""
    return space.design(active,design_seed+5000) if active else np.empty((0,space.d))


def native_centered_log_error_risk(log_native,log_approximate,weights):
    """Coverage-safe centred log-error variance under native posterior weights."""
    p=np.asarray(weights,float);p=p/p.sum();a=np.asarray(log_native);b=np.asarray(log_approximate)
    finite=np.isfinite(a)&np.isfinite(b)
    if np.any((p>0)&~finite):return {'risk':np.inf,'MCSE_delta':None,'finite_on_native_support':False}
    delta=np.zeros(len(p));delta[finite]=a[finite]-b[finite]
    centred=delta-p@delta;variance=float(p@(centred**2))
    influence=p*(centred**2-variance)
    mcse=.5*np.sqrt(len(p)/(len(p)-1)*np.sum(influence**2))
    return {'risk':.5*variance,'MCSE_delta':float(mcse),'finite_on_native_support':True}


def _gp_response_jacobian(problem,z,step=1e-3):
    def mean(v):
        prediction=problem.predictions(v)[0]
        weights=getattr(problem,'weights',np.ones(len(prediction))/len(prediction))
        return np.asarray(weights)@prediction
    return finite_difference(mean,np.asarray(z,float),step=step,valid=problem.space.valid)


def fit_gp_posterior_mixture(problem,z,weights,centres=256,seed=1701,uniform_weight=.03,bandwidth=None):
    """Known full-space Student mixture from a GP-only posterior cloud.

    Means are systematic posterior resamples; every scale matrix is a local
    frozen-GP Gauss-Newton inverse, with a Scott bandwidth. No native target or
    reference population is accepted by this interface.
    """
    z=np.asarray(z,float);w=np.asarray(weights,float);w=w/w.sum();rng=np.random.default_rng(seed)
    u=(np.arange(centres)+rng.random())/centres;ids=np.searchsorted(np.cumsum(w),u,side='right')
    means=z[np.minimum(ids,len(z)-1)];d=problem.space.d
    h2=centres**(-2/(d+4)) if bandwidth is None else float(bandwidth)
    covariances=[]
    for state in means:
        J=_gp_response_jacobian(problem,state);P=J.T@problem.observation.precision@J
        eig,U=np.linalg.eigh((P+P.T)/2)
        C=(U*(1/np.maximum(eig,12.))[None,:])@U.T
        covariances.append(h2*C+np.eye(d)*1e-7)
    proposal=StudentMixture(np.ones(centres),means,np.asarray(covariances),df=7.,uniform_weight=uniform_weight)
    report={'centres':centres,'seed':seed,'bandwidth_squared':h2,'kernel':'full-space Student7 with local frozen-GP Gauss-Newton scale; unit-box uniform safeguard',
            'native_calls':0,'reference_population_used':False,'centre_indices':ids,
            'local_scale_rule':'h2 * inverse(J_GP.T Sigma_obs^-1 J_GP with eigenvalue floor12) +1e-7I'}
    return proposal,report


def build_gp_proposal(problem,outdir,seed=1701,centres=256,pilot_size=8192,final_population=65536,
                      pilot_populations=3,starts=8,batch_size=4096):
    """Construct and freeze a GP-only learned proposal for BOTH exact methods.

    Dependencies are solely the frozen complete-response GP, observations and
    prior. Native LS/EM pilots, reference arrays and generating coordinates are
    never accessed. Independent GP-importance populations are proposal fitting
    data, not an original-likelihood posterior reference.
    """
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    existing=outdir/'gp_proposal_summary.json'
    if existing.exists():
        report=json.loads(existing.read_text());return StudentMixture.from_dict(report['proposal']),report
    started=time.perf_counter();cpu=time.process_time();rng=np.random.default_rng(seed);d=problem.space.d
    def logbatch(z):
        z=np.asarray(z)
        return np.concatenate([_surrogate_log_batch(problem,z[i:i+batch_size]) for i in range(0,len(z),batch_size)])
    training=np.vstack([gp.x for gp in problem.gps.values()])
    candidates=np.vstack([training,problem.space.design(max(64,8*d),seed)])
    scores=logbatch(candidates);candidate_starts=candidates[np.argsort(scores)[-starts:]]
    modes=[];mode_reports=[]
    for initial in candidate_starts:
        fit=minimize(lambda v:-problem.loglike(v) if problem.space.valid(v) else 1e40,initial,
                method='L-BFGS-B',bounds=[(0.,1.)]*d,options={'maxiter':100,'ftol':1e-10})
        state=fit.x if problem.space.valid(fit.x) else initial
        J=_gp_response_jacobian(problem,state);P=J.T@problem.observation.precision@J
        eig,U=np.linalg.eigh((P+P.T)/2);C=(U*(1/np.maximum(eig,12.))[None,:])@U.T
        modes.append((state,C));mode_reports.append({'z':state,'log_GP':problem.loglike(state),'success':fit.success,'nfev':fit.nfev})
    initial_means=np.repeat(np.asarray([x[0] for x in modes]),2,axis=0)
    initial_cov=np.empty((2*len(modes),d,d));initial_cov[::2]=np.asarray([x[1] for x in modes]);initial_cov[1::2]=np.asarray([x[1] for x in modes])*3
    proposal=StudentMixture(np.tile([.7,.3],len(modes)),initial_means,initial_cov,df=7,uniform_weight=.08)
    pilots=[]
    for epoch in range(pilot_populations):
        z=proposal.sample(pilot_size,rng);lp=logbatch(z);lq=proposal.logpdf(z);w,ess,lz=importance_weights(lp,lq)
        s=weighted_summary(z,w);C=s['covariance']+np.eye(d)*1e-5
        proposal=StudentMixture(np.r_[.7,.3*proposal.weights/proposal.weights.sum()],np.vstack([s['mean'],proposal.means]),
                     np.concatenate([1.2*C[None],proposal.covariances]),df=7,uniform_weight=.03)
        pilots.append({'population':epoch+1,'n':pilot_size,'ESS':ess,'logZ_GP':lz,'proposal_after':proposal.serialise()})
        np.savez_compressed(outdir/f'GP_only_pilot_{epoch+1}.npz',z=z,log_GP=lp,logq=lq,weights=w)
    z=proposal.sample(final_population,rng);lp=logbatch(z);lq=proposal.logpdf(z);w,ess,lz=importance_weights(lp,lq)
    if ess<max(400,final_population/100):raise RuntimeError('GP-only construction cloud ESS insufficient; enlarge/refit before freezing')
    np.savez_compressed(outdir/'GP_only_construction_cloud.npz',z=z,log_GP=lp,logq=lq,weights=w)
    summary=weighted_summary(z,w)
    final,kernel_report=fit_gp_posterior_mixture(problem,z,w,centres=centres,seed=seed+193)
    validation=final.sample(8192,np.random.default_rng(seed+7919));vlp=logbatch(validation);vlq=final.logpdf(validation)
    vw,vess,vlz=importance_weights(vlp,vlq)
    np.savez_compressed(outdir/'GP_only_proposal_validation.npz',z=validation,log_GP=vlp,logq=vlq,weights=vw)
    rw_covariance=(summary['covariance']+np.eye(d)*1e-6)*(.25*2.38**2/d)
    from vpsc_opt.diagnostics import conditional_information
    information={name:np.zeros((len(group),len(group))) for name,group in problem.case.get('groups',{}).items() if group}
    L=np.linalg.cholesky(problem.observation.covariance)
    for state in final.means[np.linspace(0,len(final.means)-1,min(16,len(final.means)),dtype=int)]:
        S=solve_triangular(L,_gp_response_jacobian(problem,state),lower=True)
        for name,group in problem.case.get('groups',{}).items():
            if group:information[name]+=conditional_information(S,group)/min(16,len(final.means))
    report={'purpose':'GP-only final proposal construction for direct original-likelihood MH and DA',
            'seed':seed,'mode_fits':mode_reports,'GP_pilots':pilots,'construction_population':final_population,
            'construction_ESS':ess,'construction_logZ_GP':lz,'GP_posterior_summary':summary,
            'proposal':final.serialise(),'kernel_construction':kernel_report,'rw_covariance':rw_covariance,
            'independence_probability':.5,'GP_proposal_validation_ESS':vess,'GP_proposal_validation_logZ':vlz,
            'GP_proposal_validation_population':len(validation),'GP_proposal_validation_ESS_fraction':vess/len(validation),
            'GP_proposal_validation_max_normalised_weight':float(np.max(vw)),
            'GP_proposal_validation_max_p_over_qZ':float(len(vw)*np.max(vw)),
            'construction_logZ_GP_MCSE_delta':float(np.sqrt(max((len(w)*np.sum(w*w)-1)/(len(w)-1),0.))),
            'GP_proposal_validation_logZ_MCSE_delta':float(np.sqrt(max((len(vw)*np.sum(vw*vw)-1)/(len(vw)-1),0.))),
            'GP_validation_logZ_difference':vlz-lz,'native_calls':0,'reference_arrays_or_native_warmup_used':False,
            'conditional_information':information,'conditional_eigenvalues':{name:np.linalg.eigvalsh(a) for name,a in information.items()},
            'construction_cloud_file':str(outdir/'GP_only_construction_cloud.npz'),
            'proposal_validation_file':str(outdir/'GP_only_proposal_validation.npz'),
            'frozen_proposal_file':str(outdir/'frozen_GP_learned_proposal.json'),
            'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-started,
            'dependencies':'own frozen GP arrays, observed values/covariance, constrained prior only; charge GP training and this construction to BOTH exact methods'}
    save_json(existing,report);save_json(outdir/'frozen_GP_learned_proposal.json',final.serialise())
    return final,report


def posterior_metrics(problem,reference):
    z=reference['z'];p=reference['weights'];logp=reference['logp'];logq=reference['logq']
    approx=_surrogate_log_batch(problem,z);q,ess,logza=importance_weights(approx,logq)
    native_risk=native_centered_log_error_risk(logp,approx,p)
    exact_summary=weighted_summary(z,p);approx_summary=weighted_summary(z,q)
    sd=np.sqrt(np.maximum(np.diag(exact_summary['covariance']),1e-14))
    zexact=logsumexp(logp-logq)-np.log(len(z));pos=(p>0)&np.isfinite(approx)&np.isfinite(logp)
    kl_forward=float(np.sum(p[pos]*(logp[pos]-approx[pos]))+logza-zexact)
    pos=(q>0)&np.isfinite(approx)&np.isfinite(logp)
    # Infinite exact-zero prior entries also have zero surrogate probability;
    # numerical underflow is avoided by retaining original finite log densities.
    kl_reverse=float(np.sum(q[pos]*(approx[pos]-logp[pos]))+zexact-logza)
    delta=np.zeros(len(z));finite=np.isfinite(approx)&np.isfinite(logp)
    delta[finite]=logp[finite]-approx[finite]
    expected_delta=float(p@delta);expected_reverse_delta=float(q@(-delta))
    influence_forward=p*(delta-expected_delta-1)+q
    influence_reverse=q*(-delta-expected_reverse_delta-1)+p
    mcse_factor=len(z)/(len(z)-1)
    kl_forward_mcse=float(np.sqrt(mcse_factor*np.sum(influence_forward**2)))
    kl_reverse_mcse=float(np.sqrt(mcse_factor*np.sum(influence_reverse**2)))
    mean_delta_mcse=np.sqrt(mcse_factor*np.sum((q[:,None]*(z-approx_summary['mean'])-p[:,None]*(z-exact_summary['mean']))**2,axis=0))/sd
    half=len(z)//2
    _,approx_ess1,approx_logz1=importance_weights(approx[:half],logq[:half])
    _,approx_ess2,approx_logz2=importance_weights(approx[half:],logq[half:])
    approx_stable=bool(min(approx_ess1,approx_ess2)>=400/3 and abs(approx_logz1-approx_logz2)<.2)
    covdelta=(approx_summary['covariance']-exact_summary['covariance'])/sd[:,None]/sd[None,:]
    return {'mean_standardised':(approx_summary['mean']-exact_summary['mean'])/sd,
            'max_abs_mean_standardised':float(np.max(abs((approx_summary['mean']-exact_summary['mean'])/sd))),
            'covariance_standardised_frobenius':float(np.linalg.norm(covdelta,'fro')),
            'quantile_standardised_max':float(np.max(abs(approx_summary['quantiles']-exact_summary['quantiles'])/sd)),
            'KL_native_to_GPmean':kl_forward,'KL_GPmean_to_native':kl_reverse,
            'native_posterior_centered_log_error_risk':native_risk['risk'],
            'native_posterior_centered_log_error_risk_MCSE_delta':native_risk['MCSE_delta'],
            'native_posterior_centered_log_error_risk_reliable':bool(reference['summary']['ess']>=400 and native_risk['finite_on_native_support']),
            'centered_log_error_risk_integration_measure':'native original-likelihood posterior',
            'KL_native_to_GPmean_MCSE_delta':kl_forward_mcse,'KL_GPmean_to_native_MCSE_delta':kl_reverse_mcse,
            'mean_discrepancy_standardised_MCSE_delta':mean_delta_mcse,
            'KL_reliable':bool(ess>=400 and reference['summary']['ess']>=400 and approx_stable),
            'surrogate_half_IS_ess':[approx_ess1,approx_ess2],
            'surrogate_half_logZ_difference':abs(approx_logz1-approx_logz2),
            'logZ_GPmean_MCSE_delta':float(np.sqrt(max((len(q)*np.sum(q*q)-1)/(len(q)-1),0.))),
            'logZ_GPmean_minus_native_MCSE_delta':float(np.sqrt(mcse_factor*np.sum((q-p)**2))),
            'surrogate_IS_ess':ess,'reference_IS_ess':reference['summary']['ess'],
            'logZ_GPmean':logza,'logZ_native':zexact,'surrogate_summary':approx_summary,'native_summary':exact_summary,
            'integration':'same frozen independent reference proposal population with separately normalised native and GP-mean weights'}


def train_strategy(target,outdir,strategy='conditional',seed=17,pilot=None,active=None,posterior_states=32,
                   surrogate_steps=160,candidate_count=64,workers=4,reference=None):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);started=time.perf_counter();cpu=time.process_time();event0=len(target.runner.events)
    target.phase='active_training_'+strategy+'_seed_'+str(seed)
    d=target.space.d;pilot=4*(d+1) if pilot is None else pilot;active=4*d if active is None else active
    case=copy.deepcopy(target.case)
    if strategy=='joint':case['groups']={'joint':list(range(d))}
    elif strategy not in ('conditional','density','space_filling'):raise ValueError(strategy)
    tasks=target.tasks;design=target.space.design(pilot,seed);data={};gps={};queries=[];rng=np.random.default_rng(seed)
    active_design=budget_latin_hypercube(target.space,active,seed)
    metric_cpu=0.;metric_wall=0.
    def fit(name):gps[name]=BlockGP().fit(*data[name],optimise=True)
    def save_gps(epoch):
        for name,gp in gps.items():
            np.savez_compressed(outdir/f'query_{epoch:02d}_{name}_gp.npz',x=gp.x,y=data[name][1],mean=gp.mean,
                                length_scale=gp.length_scale,output_covariance=gp.B,nugget=np.array(gp.nugget))
    for task in tasks:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            y=list(pool.map(lambda z:target.evaluate(target.space.physical(z),task)['vector'],design))
        data[task['name']]=[design.copy(),np.asarray(y)];fit(task['name'])
    save_gps(0)
    pilot_checkpoint={'completed_queries':0,'python_cpu_seconds':time.process_time()-cpu,
                      'wall_seconds':time.perf_counter()-started,'cost':target.cost_snapshot(event0)}
    save_json(outdir/'pilot_checkpoint.json',pilot_checkpoint)
    for epoch in range(active+1):
        problem=ActiveProblem(case,target.obs,gps,target.slices)
        metric_c0=time.process_time();metric_w0=time.perf_counter()
        metrics=posterior_metrics(problem,reference) if reference is not None else None
        metric_cpu+=time.process_time()-metric_c0;metric_wall+=time.perf_counter()-metric_w0
        if epoch==active:
            final_metrics=metrics;break
        z,prop,modes,diag=posterior_cloud(problem,seed+epoch,steps=surrogate_steps,states=posterior_states)
        p=np.full(len(z),1/len(z));k,b=problem.log_covariance(z);summaries=problem.summaries(z,p)
        linear=log_risk(k,p);audited,kind=problem.audit_risk(z,p,k,seed=seed+epoch)
        relative=abs(audited-linear)/max(audited,1e-12)
        npart=candidate_count//2;nprior=max(1,int(.3*candidate_count));nlocal=candidate_count-npart-nprior
        pc=z[rng.choice(len(z),npart,replace=True)]
        lc=np.clip(modes[rng.integers(len(modes),size=nlocal)]+rng.multivariate_normal(np.zeros(d),prop*4,size=nlocal),0,1)
        lc=np.array([v for v in lc if target.space.valid(v)]).reshape(-1,d)
        candidates=np.vstack([pc,lc,target.space.design(nprior,seed+1000+epoch)])
        costs={}
        for task in tasks:
            timing=[e.get('historical_wall_seconds',e['wall_seconds']) for e in target.runner.events if e['task']==task['name']]
            timing=[v for v in timing if v>0]
            costs[task['name']]=float(np.median(timing)) if timing else 1.
        if strategy=='space_filling':
            task=tasks[epoch%len(tasks)];chosen={'task':task['name'],'z':active_design[epoch],
                'score':0.,'exploration':True,'risk':linear,'ranking_policy':'budget-sized Latin hypercube with alternating tasks'}
        else:
            chosen=select_query(problem,z,p,candidates,costs,summaries,b,k,beta=0. if strategy=='density' else 1.,
                explore=(epoch+1)%5==0 or (relative>.2 and (epoch+1)%2==0),prior_start=len(pc)+len(lc))
            task=next(t for t in tasks if t['name']==chosen['task'])
        vector=target.evaluate(target.space.physical(chosen['z']),task)['vector'];x,y=data[task['name']]
        data[task['name']]=[np.vstack([x,chosen['z']]),np.vstack([y,vector])];fit(task['name'])
        chosen.update(epoch=epoch+1,quadratic_risk=audited,audit_kind=kind,audit_relative_difference=relative,
                      group_eigenvalues={s['name']:s['eigenvalues'] for s in summaries},metrics_before=metrics,
                      posterior_cloud_diagnostics=diag,cost_snapshot=target.cost_snapshot(event0),
                      cumulative_python_cpu_seconds=time.process_time()-cpu-metric_cpu,
                      cumulative_wall_seconds=time.perf_counter()-started-metric_wall)
        queries.append(chosen);save_json(outdir/'acquisition.json',queries);save_gps(epoch+1)
        print(f'{target.case["material"]} seed{seed} {strategy} query{epoch+1}/{active} risk={linear:.3g}',flush=True)
    report={'strategy':strategy,'seed':seed,'observation_seed':target.observation_seed,'pilot_per_task':pilot,'active_complete_histories':active,
            'groups':case['groups'],'beta':0 if strategy=='density' else 1,'metrics':final_metrics,'cost':target.cost_snapshot(event0),
            'wall_seconds':time.perf_counter()-started-metric_wall,'python_cpu_seconds':time.process_time()-cpu-metric_cpu,
            'validation_metrics_python_cpu_seconds':metric_cpu,'validation_metrics_wall_seconds':metric_wall,
            'wall_seconds_including_validation_metrics':time.perf_counter()-started,
            'pilot_checkpoint':pilot_checkpoint,
            'source':'unchanged vpsc_opt ActiveProblem, BlockGP, conditional/centred complete-history query decrement',
            'queries':queries}
    save_json(outdir/'training_summary.json',report)
    target.save_events(outdir/'native_events.json.gz',event0)
    return problem,report


def marginal_screen(problem,z):
    """Frozen predictive Gaussian screen; exact target remains original solver."""
    if not problem.space.valid(z):return -np.inf
    predictions=problem.predictions(z)[0];values=[]
    for k in range(len(problem.weights)):
        covariance=problem.observation.covariance.copy()
        for task in problem.tasks:
            if task['texture_id']==k:
                s=problem.slices[task['path']];covariance[s,s]+=problem.gps[task['name']].query_variance(z)
        f=cho_factor(covariance,lower=True);r=problem.observation.values-predictions[k]
        values.append(-.5*(len(r)*np.log(2*np.pi)+2*np.log(np.diag(f[0])).sum()+r@cho_solve(f,r)))
    return float(logsumexp(np.asarray(values)+np.log(problem.weights)))


def _component_log_stage1(screen_current,screen_new,log_q_ratio,mode):
    return min(0.,screen_new-screen_current+log_q_ratio) if mode=='da' else 0.


def _component_log_stage2(exact_current,exact_new,screen_current,screen_new,log_q_ratio,mode):
    return min(0.,exact_new-exact_current+screen_current-screen_new) if mode=='da' else min(0.,exact_new-exact_current+log_q_ratio)


def independence_sample(exact,screen,proposal,initial,steps=1000,seed=1,mode='da',state=None,
                        rw_covariance=None,independence_probability=1.):
    """Frozen mixture of component-wise reversible MH/DA kernels.

    Component selection is state independent. Independence uses g(x)/g(y);
    symmetric Gaussian random walk uses ratio1. Each component preserves the
    target, hence their fixed mixture does too. Coordinates are never clipped.
    """
    if not 0<=independence_probability<=1:raise ValueError('Kernel probability outside[0,1]')
    if independence_probability<1 and rw_covariance is None:raise ValueError('Random-walk covariance required')
    if mode not in ('mh','da'):raise ValueError(mode)
    rng=np.random.default_rng(seed);current=np.asarray(initial,float).copy()
    rw_root=None if rw_covariance is None else np.linalg.cholesky(np.asarray(rw_covariance,float))
    if state is None:
        logp=float(exact(current));logscreen=float(screen(current)) if mode=='da' else 0.
    else:logp=state['logp'];logscreen=state['logscreen']
    logq=float(proposal.logpdf(current)[0]);samples=[];logs=[];accepted=stage1=0;calls=int(state is None)
    # Independence candidates are generated in advance. RW candidates depend on
    # the current state and use a fixed covariance at every retained iteration.
    proposals=proposal.sample(steps,rng);logqs=proposal.logpdf(proposals)
    if independence_probability==1:component=np.zeros(steps,dtype=np.int8)
    elif independence_probability==0:component=np.ones(steps,dtype=np.int8)
    else:component=(rng.random(steps)>=independence_probability).astype(np.int8)
    proposed_logp=np.full(steps,np.nan);proposed_screen=np.full(steps,np.nan)
    passed=np.zeros(steps,bool);taken=np.zeros(steps,bool);qr=np.zeros(steps)
    for i in range(steps):
        if component[i]==1:
            proposals[i]=current+rw_root@rng.normal(size=len(current))
            logqs[i]=proposal.logpdf(proposals[i])[0]
        candidate=proposals[i];newlogq=logqs[i]
        log_q_ratio=logq-newlogq if component[i]==0 else 0.;qr[i]=log_q_ratio
        if mode=='da':
            screen_new=float(screen(candidate))
        elif mode=='mh':screen_new=0.;loga=0.
        loga=_component_log_stage1(logscreen,screen_new,log_q_ratio,mode)
        proposed_screen[i]=screen_new
        if np.isfinite(screen_new) and np.log(rng.random())<min(0.,loga):
            stage1+=1;newlogp=float(exact(candidate));calls+=1;proposed_logp[i]=newlogp;passed[i]=True
            loga2=_component_log_stage2(logp,newlogp,logscreen,screen_new,log_q_ratio,mode)
            if np.isfinite(newlogp) and np.log(rng.random())<min(0.,loga2):
                current=candidate.copy();logp=newlogp;logscreen=screen_new;logq=newlogq;accepted+=1;taken[i]=True
        samples.append(current.copy());logs.append(logp)
    return {'samples':np.asarray(samples),'log_density':np.asarray(logs),'accepted':accepted,'stage1_accepted':stage1,
            'exact_calls':calls,'iterations':steps,'state':{'logp':logp,'logscreen':logscreen},
            'proposal_trace':{'proposed_z':proposals,'proposed_logq':logqs,'proposed_screen':proposed_screen,
                              'proposed_logp':proposed_logp,'stage1_passed':passed,'accepted':taken,
                              'component':component,'component_log_q_reverse_minus_forward':qr}}


def diagnostic_summaries(problem,chains):
    flat=chains.reshape(-1,chains.shape[-1]);subset=flat[np.linspace(0,len(flat)-1,min(24,len(flat)),dtype=int)]
    diagnostics={'coordinates':chain_diagnostics(chains)};information={}
    for group in problem.summaries(subset,np.full(len(subset),1/len(subset))):
        name=group['name'];psi,W,eig=weak_summary(flat,group['information'],problem.case['groups'][name],np.full(len(flat),1/len(flat)))
        diagnostics[name]=chain_diagnostics(psi.reshape(chains.shape[0],chains.shape[1],-1))
        information[name]={'information':group['information'],'eigenvalues':eig,'components':psi.shape[1]}
    passed=all(d['converged'] for d in diagnostics.values())
    return {'converged':passed,'diagnostics':diagnostics,'mechanism_summary_definition':information,
            'rhat_max':max(d['rhat_max'] or np.inf for d in diagnostics.values()),'ess_min':min(d['ess_min'] for d in diagnostics.values())}


def corrected_chains(target,problem,proposal,outdir,seed=2026111602,mode='da',batch_steps=600,burn=200,max_extensions=24,
                     screen_kind='marginal',workers=4,initial=None,rw_covariance=None,independence_probability=1.):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);started=time.perf_counter();event0=len(target.runner.events);cpu=time.process_time()
    target.phase='corrected_sampling_'+mode
    frozen=proposal.serialise()
    frozen['transition_kernel']={'independence_probability':independence_probability,'rw_covariance':rw_covariance,
         'mixture':'state-independent component choice; each component separately reversible with its conditional proposal ratio'}
    save_json(outdir/'frozen_sampling_proposal.json',frozen)
    screen=(lambda z:marginal_screen(problem,z)) if screen_kind=='marginal' else problem.loglike
    rng=np.random.default_rng(seed);starts=[]
    if initial is not None:starts=list(np.atleast_2d(initial))
    while len(starts)<4:
        candidates=proposal.sample(16,rng)
        valid=[z for z in candidates if target.space.valid(z)]
        starts.extend(valid[:4-len(starts)])
    chains=[[] for _ in range(4)];logs=[[] for _ in range(4)];states=[None]*4;stats=[]
    for extension in range(max_extensions):
        def one(j):
            start=starts[j] if not chains[j] else chains[j][-1][-1]
            return independence_sample(target.exact,screen,proposal,start,steps=batch_steps,
                    seed=seed+j*100000+extension*7919,mode=mode,state=states[j],
                    rw_covariance=rw_covariance,independence_probability=independence_probability)
        with ThreadPoolExecutor(max_workers=workers) as pool:result=list(pool.map(one,range(4)))
        for j,r in enumerate(result):
            chains[j].append(r['samples']);logs[j].append(r['log_density']);states[j]=r['state']
            np.savez_compressed(outdir/f'proposal_trace_chain_{j+1}_extension_{extension+1:02d}.npz',**r['proposal_trace'])
            stats.append({'chain':j+1,'extension':extension+1,**{k:v for k,v in r.items() if k not in ('samples','log_density','state','proposal_trace')}})
        z=np.array([np.concatenate(c) for c in chains]);lp=np.array([np.concatenate(c) for c in logs]);post=z[:,burn:]
        diag=diagnostic_summaries(problem,post)
        np.savez_compressed(outdir/'chains.npz',unit_chains=z,log_density=lp,burn=np.array(burn),physical_samples=target.space.physical(post.reshape(-1,target.space.d)))
        report={'mode':mode,'screen':screen_kind if mode=='da' else None,
                'screen_formula':'log sum_k w_k N(y; GPmean_k(z), Sigma_obs + blockdiag(C_GP_task(z,z)))' if mode=='da' and screen_kind=='marginal' else 'GP mean original observation likelihood',
                'proposal':'frozen reversible component mixture: independence Student/Gaussian-uniform uses logg(current)-logg(proposed); symmetric Gaussian random walk uses0; DA stage2 is original-minus-screen ratio',
                'independence_probability':independence_probability,'rw_covariance':rw_covariance,
                'seed':seed,'burn_per_chain':burn,'steps_per_chain':z.shape[1],'diagnostics':diag,'stats':stats,
                'exact_calls':sum(s['exact_calls'] for s in stats),'acceptance':sum(s['accepted'] for s in stats)/(4*z.shape[1]),
                'stage1_acceptance':sum(s['stage1_accepted'] for s in stats)/(4*z.shape[1]),
                'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-started,'python_cpu_seconds':time.process_time()-cpu,
                'initial_states':starts,'proposal_unchanged_after_burn':True}
        save_json(outdir/'sampling_summary.json',report)
        target.save_events(outdir/'native_events.json.gz',event0)
        print(f'{target.case["material"]} {mode} extension{extension+1} n={z.shape[1]} Rhat={diag["rhat_max"]:.4f} ESS={diag["ess_min"]:.1f}',flush=True)
        if diag['converged']:return post,report
    raise RuntimeError(f'{mode} corrected chains remain unconverged; retained diagnostics {outdir}')
