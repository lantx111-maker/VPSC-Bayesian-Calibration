"""Exact-density finite-shear Voce proposal preconditioning for native HCP12.

The original twelve coefficients, unit-box prior, and native model are
unchanged. Only the independence proposal uses four triangular coordinate
maps, with their exact Jacobian included in its density on original z.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]/'reproducibility'))
import numpy as np
from production_common import StudentMixture,importance_weights,weighted_summary,save_json


class VoceFeatureMixture:
    def __init__(self,lower,upper,theta1,weights,means,covariances,gamma=.15,df=7,uniform_weight=.05):
        self.lower=np.asarray(lower,float).reshape(4,3);self.upper=np.asarray(upper,float).reshape(4,3)
        self.width=self.upper-self.lower;self.theta1=np.asarray(theta1,float);self.gamma=float(gamma)
        self.inner=StudentMixture(weights,means,covariances,df=df,uniform_weight=0.)
        self.d=12;self.df=df;self.uniform_weight=float(uniform_weight)
        self.weights=np.asarray(weights,float)/np.sum(weights);self.means=np.asarray(means,float);self.covariances=np.asarray(covariances,float)
        self.hmin=self._hardening(self.lower[:,1],self.lower[:,2]);self.hmax=self._hardening(self.upper[:,1],self.upper[:,2])
        self.hspan=self.hmax-self.hmin
        if np.any(self.hspan<=0):raise ValueError('Monotone finite-shear hardening coordinates required')
    def _hardening(self,tau1,theta0):
        return (tau1+self.theta1*self.gamma)*(-np.expm1(-theta0*self.gamma/tau1))
    def _limits(self,tau1):
        lower=self._hardening(tau1,self.lower[:,2]);upper=self._hardening(tau1,self.upper[:,2])
        return lower,upper-lower
    def transform(self,z):
        z=np.atleast_2d(z);a=z.reshape(-1,4,3);theta=self.lower+self.width*a
        lower,span=self._limits(theta[:,:,1])
        out=a.copy();out[:,:,2]=(self._hardening(theta[:,:,1],theta[:,:,2])-lower)/span
        return out.reshape(-1,12)
    def inverse(self,features):
        a=np.atleast_2d(features).reshape(-1,4,3);out=a.copy();tau1=self.lower[:,1]+self.width[:,1]*a[:,:,1]
        lower,span=self._limits(np.where(tau1>0,tau1,1.))
        h=lower+span*a[:,:,2]
        good=np.all((a>=0)&(a<=1),axis=(1,2))&np.all(tau1>0,axis=1)
        ratio=np.zeros_like(tau1);ratio[good]=h[good]/(tau1[good]+self.theta1*self.gamma)
        good&=np.all((ratio>0)&(ratio<1),axis=1)
        theta0=np.zeros_like(tau1);theta0[good]=-tau1[good]/self.gamma*np.log1p(-ratio[good])
        out[:,:,2]=(theta0-self.lower[:,2])/self.width[:,2]
        good&=np.all((out>=0)&(out<=1),axis=(1,2))
        z=out.reshape(-1,12);z[~good]=-1.
        return z
    def log_jacobian(self,z):
        a=np.atleast_2d(z).reshape(-1,4,3);theta=self.lower+self.width*a
        t1=theta[:,:,1];t0=theta[:,:,2]
        _,span=self._limits(t1)
        derivative=self.width[:,2]*(t1+self.theta1*self.gamma)*self.gamma/t1*np.exp(-t0*self.gamma/t1)/span
        return np.log(derivative).sum(axis=1)
    def transformation_jacobian(self,z):
        a=np.asarray(z).reshape(4,3);theta=self.lower+self.width*a;J=np.eye(12)
        t1=theta[:,1];t0=theta[:,2];x=t0*self.gamma/t1;e=np.exp(-x);A=t1+self.theta1*self.gamma
        lower,span=self._limits(t1);H=self._hardening(t1,t0)
        dH=1-e-A*e*x/t1
        xlo=self.lower[:,2]*self.gamma/t1;elo=np.exp(-xlo)
        xhi=self.upper[:,2]*self.gamma/t1;ehi=np.exp(-xhi)
        dlo=1-elo-A*elo*xlo/t1;dhi=1-ehi-A*ehi*xhi/t1
        for f in range(4):
            J[3*f+2,3*f+1]=self.width[f,1]*((dH[f]-dlo[f])*span[f]-(H[f]-lower[f])*(dhi[f]-dlo[f]))/span[f]**2
            J[3*f+2,3*f+2]=self.width[f,2]*A[f]*e[f]*self.gamma/t1[f]/span[f]
        return J
    def sample(self,n,rng):
        z=self.inverse(self.inner.sample(n,rng));uniform=rng.random(n)<self.uniform_weight
        z[uniform]=rng.random((uniform.sum(),12));return z
    def logpdf(self,z):
        z=np.atleast_2d(np.asarray(z,float));out=np.full(len(z),-np.inf);valid=np.all((z>=0)&(z<=1),axis=1)
        if valid.any():
            density=self.inner.logpdf(self.transform(z[valid]))+self.log_jacobian(z[valid])+np.log1p(-self.uniform_weight)
            out[valid]=np.logaddexp(density,np.log(self.uniform_weight)) if self.uniform_weight else density
        out[np.all(z==-1,axis=1)]=0.  # zero-target rejected atom; its mass never enters an accepted ratio
        return out
    def serialise(self):
        return {'kind':'voce_feature_student_uniform','lower':self.lower.ravel(),'upper':self.upper.ravel(),
            'fixed_theta1':self.theta1,'gamma':self.gamma,'weights':self.weights,'means':self.means,
            'covariances':self.covariances,'df':self.df,'uniform_weight':self.uniform_weight,
            'transform':'per-family (z_tau0,z_tau1,(H-Hmin(tau1))/(Hmax(tau1)-Hmin(tau1))), H=(tau1+theta1*Gamma)*(1-exp(-theta0*Gamma/tau1))',
            'density':'Student feature density times exact triangular |dFeature/dz| plus original-unit uniform',
            'target_or_prior_changed':False,'original_coefficient_dimension':12,
            'invalid_feature_draws':'outside original prior rejected; no clipping or conditional truncation'}
    @classmethod
    def from_dict(cls,d):return cls(d['lower'],d['upper'],d['fixed_theta1'],d['weights'],d['means'],d['covariances'],d['gamma'],d['df'],d['uniform_weight'])


def data_derived_feature_base(target,warmup):
    a=np.load(warmup/'native_covariance_repair_v3.npz');states=a['fitted_states'];unit_cov=a['unit_covariances']
    t1=[target.case['full_parameters'][f][3] for f in ['basal','prismatic','pyramidal','twinning']]
    dummy=VoceFeatureMixture(target.space.lower,target.space.upper,t1,[1.],[np.zeros(12)],[np.eye(12)],gamma=.15)
    means=[];covs=[]
    for z,c in zip(states,unit_cov):
        J=dummy.transformation_jacobian(z);feature_cov=J@c@J.T+np.eye(12)*1e-9
        means.extend([dummy.transform(z)[0],dummy.transform(z)[0]]);covs.extend([feature_cov*1.5,feature_cov*4.])
    paths=[];zz=[];ll=[]
    for folder in ['native_scale_v3']:
        for path in sorted((warmup/folder).glob('adaptive_*.npz')):
            p=np.load(path);valid=np.all((p['z']>=0)&(p['z']<=1),axis=1)&np.isfinite(p['logp'])
            zz.append(p['z'][valid]);ll.append(p['logp'][valid]);paths.append(str(path))
    poolz=np.vstack(zz);logp=np.concatenate(ll);likelihood_weights=np.exp((logp-logp.max())/4.);likelihood_weights/=likelihood_weights.sum()
    feature=dummy.transform(poolz);s=weighted_summary(feature,likelihood_weights)
    global_cov=s['covariance']+.1*np.mean(covs,axis=0)+np.eye(12)*1e-7
    means.append(s['mean']);covs.append(global_cov*1.3)
    weights=np.r_[.65*np.tile([.75,.25],len(states))/len(states),.35]
    proposal=VoceFeatureMixture(target.space.lower,target.space.upper,t1,weights,means,covs,gamma=.15,uniform_weight=.05)
    return proposal,{'source_original_likelihood_pilots':paths,'source_native_covariance':str(warmup/'native_covariance_repair_v3.npz'),
        'global_proposal_fit':'native likelihood level-set weights exp((logL-max)/4); proposal fit only, not a posterior estimate',
        'truth_or_reference_covariance_used':False,'gamma_choice':'fixed total equivalent strain .15 as a proposal-coordinate scale; no physical law or coefficient change'}


def adapt_features(target,base,outdir,seed,populations=2,population_size=384,workers=3,purpose='deployment'):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);event0=len(target.runner.events);begun=time.perf_counter();cpu=time.process_time()
    target.phase=('reference_only' if purpose=='reference' else 'own_original_warmup')+'_finite_shear_feature'
    anchor=np.average(base.covariances,weights=base.weights,axis=0);records=[]
    for epoch in range(populations):
        rng=np.random.default_rng(seed+104729*epoch);path=outdir/f'adaptive_{epoch+1:02d}.npz'
        if path.exists():
            p=np.load(path);z=p['z'];lp=p['logp'];lq=p['logq']
        else:
            z=base.sample(population_size,rng);lp=target.batch(z,workers);lq=base.logpdf(z)
            np.savez_compressed(path,z=z,logp=lp,logq=lq)
        w,ess,lz=importance_weights(lp,lq);valid=np.isfinite(lp)
        f=np.zeros_like(z);f[valid]=base.transform(z[valid]);s=weighted_summary(f,w)
        covariance=s['covariance']+(.2 if ess<35 else .07)*anchor+np.eye(12)*1e-8
        weight=.35 if ess<35 else .65
        base=VoceFeatureMixture(base.lower.ravel(),base.upper.ravel(),base.theta1,
            np.r_[weight,(1-weight)*base.weights],np.vstack([s['mean'],base.means]),
            np.concatenate([covariance[None]*1.15,base.covariances]),gamma=base.gamma,uniform_weight=.05)
        finite=(lp-lq)[np.isfinite(lp-lq)]
        records.append({'population':epoch+1,'n':len(z),'ESS':ess,'logZ':lz,'max_normalised_weight':float(w.max()),
            'logweight_quantiles':np.quantile(finite,[.5,.9,.95,.99,1]),'valid_prior_fraction':float(valid.mean()),'proposal_after':base.serialise()})
        save_json(outdir/'adaptation.json',records);print('Voce feature population',epoch+1,'ESS',ess,'logZ',lz,flush=True)
    save_json(outdir/'adaptation_cost.json',{'cost':target.cost_snapshot(event0),'python_cpu_seconds':time.process_time()-cpu,
        'wall_seconds':time.perf_counter()-begun,'truth_or_reference_used':False,'original_parameter_dimension':12,
        'statistical_role':purpose,'no_reference_population_shared_with_inference':True})
    return base,records


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-for',type=Path);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--populations',type=int,default=2);p.add_argument('--population-size',type=int,default=384)
    args=p.parse_args()
    if args.wait_for:
        while not args.wait_for.exists():time.sleep(.5)
    from hcp_inference import load_target
    from production_hcp import save_events
    target=load_target();warmup=HERE/'full/20261116/inference_warmup';out=warmup/'voce_feature_v4'
    try:
        base,report=data_derived_feature_base(target,warmup);save_json(out/'initial_feature_proposal.json',base.serialise());save_json(out/'proposal_fit_provenance.json',report)
        base,records=adapt_features(target,base,out,seed=20267131,populations=args.populations,population_size=args.population_size,workers=args.workers)
        save_json(warmup/'frozen_inference_proposal_v4.json',base.serialise());save_json(warmup/'frozen_inference_proposal.json',base.serialise())
    finally:save_events(target,out/'native_events.json.gz')
