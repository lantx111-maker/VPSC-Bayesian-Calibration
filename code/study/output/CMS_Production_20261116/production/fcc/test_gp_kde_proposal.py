from types import SimpleNamespace
import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gp_kde_proposal import fit_gp_posterior_mixture
from run_fcc import StudentMixture,importance_weights,weighted_summary


def test_local_gp_mixture_on_known_gaussian_posterior():
    mean=np.array([.45,.55]);sd=np.array([.1,.12])
    space=SimpleNamespace(d=2,valid=lambda z:np.all((z>=0)&(z<=1)))
    problem=SimpleNamespace(space=space,observation=SimpleNamespace(precision=np.diag(1/sd**2)),
                            predictions=lambda z:np.atleast_2d(z)[:,None,:])
    rng=np.random.default_rng(197);base=StudentMixture([1.],[[.5,.5]],[np.eye(2)*.03],df=7,uniform_weight=.03)
    z=base.sample(40000,rng);logp=np.sum(norm.logpdf(z,loc=mean,scale=sd),axis=1)
    logp[~np.all((z>=0)&(z<=1),axis=1)]=-np.inf
    w,ess,logz=importance_weights(logp,base.logpdf(z))
    proposal,report=fit_gp_posterior_mixture(problem,z,w,centres=128,seed=98)
    x=proposal.sample(50000,rng);lp=np.sum(norm.logpdf(x,loc=mean,scale=sd),axis=1)
    lp[~np.all((x>=0)&(x<=1),axis=1)]=-np.inf
    weight,e,lz=importance_weights(lp,proposal.logpdf(x));s=weighted_summary(x,weight)
    assert abs(np.exp(lz)-1)<.025
    assert e>22000
    assert np.max(abs(s['mean']-mean))<.005
    assert report['native_calls']==0
