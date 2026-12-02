"""HCP-specific continuous proposals and response-subsetting support.

All proposal fits use observed responses, explicit native finite differences,
or independent original-likelihood importance pilots. Generating parameters
and reference covariance are never consulted.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import os
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'reproducibility'))
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares, minimize
from scipy.special import expit, logit, logsumexp
from production_common import (StudentMixture, importance_weights, weighted_summary,
                               save_json, NativeTarget)
from vpsc_opt.likelihood import GaussianObservation, mixture_loglike
from vpsc_opt.campaign import ActiveProblem, posterior_cloud
from vpsc_opt.gp import BlockGP


class LogitStudentMixture:
    """Exactly known mixture on the open unit cube, with uniform support.

    The first component density is t_df(logit(z); location, scale) times
    product_j [z_j(1-z_j)]^-1. Floating-point saturation is sent outside the
    prior and rejected; it is never clipped into an endpoint atom on target
    support. The continuous proposal density in the open cube is unchanged.
    """
    def __init__(self,weights,means,covariances,df=7.,uniform_weight=.025):
        self.inner=StudentMixture(weights,means,covariances,df=df,uniform_weight=0.)
        self.weights=np.asarray(weights,float)/np.sum(weights)
        self.means=np.asarray(means,float);self.covariances=np.asarray(covariances,float)
        self.d=self.inner.d;self.df=df;self.uniform_weight=float(uniform_weight)
        if not 0<=self.uniform_weight<1:raise ValueError('Uniform probability must be in [0,1)')
    def sample(self,n,rng):
        z=expit(self.inner.sample(n,rng))
        ids=rng.random(n)<self.uniform_weight;z[ids]=rng.random((ids.sum(),self.d))
        bad=np.any((z<=0)|(z>=1),axis=1)
        z[bad]=-1.  # exact zero target mass; no native call and no endpoint clipping
        return z
    def logpdf(self,z):
        z=np.atleast_2d(np.asarray(z,float));out=np.full(len(z),-np.inf)
        inside=np.all((z>0)&(z<1),axis=1)
        if inside.any():
            x=z[inside];v=logit(x)
            density=self.inner.logpdf(v)-np.log(x*(1-x)).sum(axis=1)+np.log1p(-self.uniform_weight)
            out[inside]=np.logaddexp(density,np.log(self.uniform_weight)) if self.uniform_weight else density
        # The uniform component includes the cube boundary as a harmless
        # measure-zero convention for evaluating existing starting states.
        if self.uniform_weight:
            boundary=np.all((z>=0)&(z<=1),axis=1)&~inside
            out[boundary]=np.log(self.uniform_weight)
        # Saturation sentinel has zero target mass. Its numerical atom weight
        # is unnecessary in MH/importance ratios because every such weight is
        # identically zero. A finite placeholder avoids -inf - (-inf).
        out[np.all(z==-1.,axis=1)]=0.
        return out
    def serialise(self):
        return {'kind':'logit_student_uniform','weights':self.weights,'means':self.means,
                'covariances':self.covariances,'df':self.df,'uniform_weight':self.uniform_weight,
                'density':'multivariate Student(logit(z)) / product[z(1-z)] mixed with unit-box uniform',
                'numerical_saturation':'outside-prior sentinel and exact rejection; open-cube density unchanged'}
    @classmethod
    def from_dict(cls,d):return cls(d['weights'],d['means'],d['covariances'],d['df'],d['uniform_weight'])


def load_target(observation_seed=20261116,stress_only=False):
    from prepare_hcp import make_config
    cfg=make_config(observation_seed);obs=np.load(HERE/f'observations_{observation_seed}.npz')
    sizes=__import__('json').loads((HERE/'observation_blocks.json').read_text())
    slices={k:(s['start'],s['stop']) for k,s in sizes.items()}
    from hcp_target import HCPNativeTarget
    cache=Path(os.environ.get('HCP_NATIVE_CACHE_DIRECTORY',str(HERE/'cache'))).resolve()
    target=HCPNativeTarget(cfg['case'],cfg['executable'],cache,observation_seed,
        observations={'values':obs['values'],'covariance':obs['covariance'],
                      'slices':slices,'generating_responses':obs['generating']})
    from hcp_native import HCPHierarchyRunner
    target.runner=HCPHierarchyRunner(cfg['executable'],cfg['case'],cache)
    return StressOnlyTarget(target) if stress_only else target


class StressOnlyTarget:
    """Subset full native histories and covariance without rerunning physics."""
    def __init__(self,base):
        self.base=base;self.runner=base.runner;self.space=base.space
        self.case=copy.deepcopy(base.case);self.case['observation_set']='stress'
        self.tasks=base.tasks;self.paths=base.paths;self.lookup=base.lookup;self.weights=base.weights
        m=self.case['stress_samples'];self.ids=np.concatenate([np.arange(s.start,s.start+m) for s in base.slices.values()])
        self.obs=GaussianObservation(base.obs.values[self.ids],base.obs.covariance[np.ix_(self.ids,self.ids)])
        self.slices={p:slice(i*m,(i+1)*m) for i,p in enumerate(self.paths)}
        self.L=np.linalg.cholesky(self.obs.covariance);self.observation_seed=base.observation_seed
        self.generating_responses=base.generating_responses[self.ids]
        self._logs={};self.created=time.perf_counter();self.process_started=time.process_time()
    @property
    def phase(self):return self.base.phase
    @phase.setter
    def phase(self,value):self.base.phase=value
    @property
    def requests(self):return self.base.requests
    def evaluate(self,theta,task):
        r=dict(self.base.evaluate(theta,task));r['vector']=r['vector'][:self.case['stress_samples']];return r
    def predict(self,z):return self.base.predict(z)[:,self.ids]
    def exact(self,z):
        if not self.space.valid(z):return -np.inf
        key=np.asarray(z,float).tobytes()
        if key not in self._logs:self._logs[key]=mixture_loglike(self.obs,self.predict(z),self.weights)[0]
        return self._logs[key]
    __call__=exact
    def residual(self,z):return solve_triangular(self.L,self.predict(z)[0]-self.obs.values,lower=True)
    def batch(self,z,workers=4):
        with ThreadPoolExecutor(max_workers=workers) as pool:return np.asarray(list(pool.map(self.exact,z)))
    def cost_snapshot(self,start=0):return self.base.cost_snapshot(start)
    def save_events(self,path,start=0):return self.base.save_events(path,start)
    def save_observation(self,outdir):
        self.base.save_observation(outdir)
        save_json(Path(outdir)/'stress_only_case.json',self.case)
        np.savez_compressed(Path(outdir)/'stress_only_observations.npz',values=self.obs.values,covariance=self.obs.covariance,
                            original_full_vector_indices=self.ids)


def pilot_problem(target,seed=17):
    a=np.load(HERE/f'pilot_{seed}.npz');gps={}
    for task in target.tasks:
        y=a[task['name']]
        if isinstance(target,StressOnlyTarget):y=y[:,:target.case['stress_samples']]
        gps[task['name']]=BlockGP().fit(a['z'],y)
    return ActiveProblem(target.case,target.obs,gps,target.slices)


def original_warmup(target,outdir,seed=713,starts=2,max_nfev=12,jac_step=.012,workers=4):
    """GP pilot locates starts; original finite differences fit each mode.

    Native finite-difference evaluations run concurrently across coordinates.
    The deliberately broad floor is prior-scale proposal regularisation, not
    a claim of identifiability. The frozen proposal remains exact-density.
    """
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    event0=len(target.runner.events);begun=time.perf_counter();cpu=time.process_time()
    target.phase='inference_original_warmup'
    problem=pilot_problem(target)
    cloud,_,modes,cloud_diag=posterior_cloud(problem,seed,steps=500,states=64)
    candidates=np.vstack([modes,cloud]);scores=np.asarray([problem.loglike(z) for z in candidates])
    selected=[]
    for i in np.argsort(scores)[::-1]:
        if all(np.linalg.norm(candidates[i]-v)>.2 for v in selected):selected.append(candidates[i])
        if len(selected)>=starts:break
    while len(selected)<starts:selected.append(target.space.design(1,seed+len(selected))[0])
    reports=[];means=[];covariances=[];unit_covariances=[];native_jacobians=[];fitted_states=[]
    def jac(z):
        shifted=[];denominators=[]
        for j in range(target.space.d):
            lo=z.copy();hi=z.copy();lo[j]=max(1e-6,z[j]-jac_step);hi[j]=min(1-1e-6,z[j]+jac_step)
            shifted.extend([lo,hi]);denominators.append(hi[j]-lo[j])
        with ThreadPoolExecutor(max_workers=workers) as pool:r=list(pool.map(target.residual,shifted))
        return np.column_stack([(r[2*j+1]-r[2*j])/denominators[j] for j in range(target.space.d)])
    for i,z0 in enumerate(selected):
        fit=least_squares(target.residual,np.clip(z0,1e-5,1-1e-5),jac=jac,
            bounds=(np.full(target.space.d,1e-5),np.full(target.space.d,1-1e-5)),max_nfev=max_nfev,
            ftol=1e-4,xtol=8e-4,gtol=5e-3)
        z=np.clip(fit.x,.002,.998);J=jac(z);F=J.T@J;eig,U=np.linalg.eigh((F+F.T)/2)
        c=(U*(1/np.maximum(eig,8.))[None,:])@U.T
        unit_covariances.append(c.copy());native_jacobians.append(J.copy());fitted_states.append(z.copy())
        transform=np.diag(1/(z*(1-z)))
        c=transform@c@transform
        # Bound extreme tail-coordinate variances from near-boundary modes.
        ee,V=np.linalg.eigh(c);c=(V*np.clip(ee,1e-6,12.)[None,:])@V.T
        means.extend([logit(z),logit(z)]);covariances.extend([c*1.5,c*4.])
        reports.append({'initial':z0,'map_candidate':z,'native_logp':target.exact(z),'cost':fit.cost,
            'success':fit.success,'nfev':fit.nfev,'njev':fit.njev,'jacobian_singular_values':np.linalg.svd(J,compute_uv=False),
            'native_jacobian_unit_step':jac_step,'proposal_information_only':True})
        save_json(outdir/'warmup_progress.json',reports)
        print('original warmup mode',i+1,'logp',target.exact(z),'nfev',fit.nfev,flush=True)
    unit_covariances=np.asarray(unit_covariances)
    np.savez_compressed(outdir/'native_covariance_repair_v3.npz',fitted_states=fitted_states,
        native_jacobians=native_jacobians,unit_covariances=unit_covariances,
        rw_proposal_covariance=unit_covariances.mean(axis=0)*(2.38**2/target.space.d)+np.eye(target.space.d)*1e-8)
    proposal=LogitStudentMixture(np.tile([.75,.25],starts),means,covariances,uniform_weight=.025)
    report={'seed':seed,'algorithm':'paired pilot GP starts followed by native least squares with parallel explicit finite differences',
        'fits':reports,'pilot_cloud_diagnostics':cloud_diag,'truth_or_reference_used':False,
        'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-begun,'python_cpu_seconds':time.process_time()-cpu,
        'proposal':proposal.serialise(),'role':'inference warmup; cost included in methods using this proposal'}
    save_json(outdir/'original_proposal_warmup.json',report)
    return proposal,report


def adapt_logit(target,proposal,outdir,seed=741,populations=3,population_size=256,workers=4):
    """Native-weighted reference or inference pilots, then freeze a known q.

    Each adaptation population is excluded from final reference integration.
    The caller identifies and separately charges the role of these pilots.
    """
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);records=[]
    rng=np.random.default_rng(seed);base=proposal;event0=len(target.runner.events);begun=time.perf_counter()
    anchor_covariance=np.average(proposal.covariances,axis=0,weights=proposal.weights)
    target.phase='reference_adaptation' if 'reference' in str(outdir) else 'inference_proposal_adaptation'
    for i in range(populations):
        path=outdir/f'adaptive_{i+1:02d}.npz'
        if path.exists():
            a=np.load(path);z=a['z'];lp=a['logp'];lq=a['logq']
        else:
            z=base.sample(population_size,rng);lp=target.batch(z,workers);lq=base.logpdf(z)
            np.savez_compressed(path,z=z,logp=lp,logq=lq)
        w,ess,logz=importance_weights(lp,lq);v=logit(np.clip(z,1e-14,1-1e-14));s=weighted_summary(v,w)
        shrinkage=.35 if ess<35 else .1
        covariance=s['covariance']+shrinkage*anchor_covariance+np.eye(target.space.d)*1e-6
        # A tempering floor prevents a tiny-ESS native pilot from collapsing q.
        effective=ess/population_size
        weight=.65 if ess>=35 else .3
        base=LogitStudentMixture(np.r_[weight,(1-weight)*base.weights],
            np.vstack([s['mean'],base.means]),np.concatenate([covariance[None]*1.25,base.covariances]),
            df=7.,uniform_weight=.025)
        record={'population':i+1,'n':population_size,'ess':ess,'logZ':logz,
                'mean_unit':weighted_summary(z,w)['mean'],'proposal_after':base.serialise(),
                'covariance_regularisation':'data-scale anchor shrinkage plus1e-6logit numerical ridge',
                'anchor_shrinkage':shrinkage,'algorithm_version':2,'seed':seed}
        records.append(record);save_json(outdir/'adaptation.json',records)
        print('logit adaptation',i+1,'ESS',ess,flush=True)
    save_json(outdir/'adaptation_cost.json',{'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-begun,
              'truth_or_reference_used':False,'pilot_role':'discarded original-likelihood adaptation; independent frozen final batches required'})
    return base,records

