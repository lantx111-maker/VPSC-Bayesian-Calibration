import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from production_common import StudentMixture, importance_weights, weighted_summary, independence_sample


def test_known_proposal_normalisation_and_importance():
    proposal=StudentMixture([.65,.25],[[-.1,.2],[.5,-.4]],
              [np.array([[.6,.13],[.13,.4]]),np.eye(2)*.8], df=7, uniform_weight=.1)
    rng=np.random.default_rng(191)
    x=proposal.sample(100000,rng)
    mu=np.array([.45,.52]); sd=np.array([.12,.16])
    inside=np.all((x>=0)&(x<=1),axis=1)
    logp=-.5*np.sum(((x-mu)/sd)**2,axis=1)-np.log(2*np.pi*np.prod(sd))
    logp[~inside]=-np.inf
    w,ess,logz=importance_weights(logp,proposal.logpdf(x))
    truth_z=np.prod(ndtr((1-mu)/sd)-ndtr(-mu/sd))
    assert abs(np.exp(logz)-truth_z)<.025
    assert ess>3000
    summary=weighted_summary(x,w)
    assert np.max(abs(summary['mean']-mu))<.007


def test_frozen_independence_da_recovers_analytic_target():
    proposal=StudentMixture([1.],[[.43,.53]],[np.diag([.18,.18])**2],df=7,uniform_weight=.05)
    mu=np.array([.47,.53]); sd=np.array([.11,.13])
    def exact(x):
        return -.5*np.sum(((x-mu)/sd)**2) if np.all((x>=0)&(x<=1)) else -np.inf
    def screen(x):
        return -.5*np.sum(((x-(mu+.04))/(sd*1.2))**2) if np.all((x>=0)&(x<=1)) else -np.inf
    for mode in ['mh','da']:
        r=independence_sample(exact,screen,proposal,mu,steps=14000,seed=901,mode=mode)
        assert np.max(abs(r['samples'][1000:].mean(axis=0)-mu))<.009
        assert r['exact_calls']<=14001
        assert r['accepted']>1800
        if mode=='da': assert r['exact_calls']<13000


def test_predictive_marginal_screen_matches_gaussian_integral():
    from types import SimpleNamespace
    from scipy.integrate import quad
    from scipy.stats import norm
    from production_common import marginal_screen
    observation=SimpleNamespace(values=np.array([.73]),covariance=np.array([[.11**2]]))
    gp=SimpleNamespace(query_variance=lambda z:np.array([[.17**2]]))
    problem=SimpleNamespace(space=SimpleNamespace(valid=lambda z:True),observation=observation,
        predictions=lambda z:np.array([[[.46]]]),weights=np.array([1.]),
        tasks=[{'texture_id':0,'path':'load','name':'load'}],slices={'load':slice(0,1)},gps={'load':gp})
    integrated=quad(lambda f:norm.pdf(.73,loc=f,scale=.11)*norm.pdf(f,loc=.46,scale=.17),-np.inf,np.inf)[0]
    assert abs(marginal_screen(problem,np.array([.5]))-np.log(integrated))<1e-10


def test_independent_reference_batches_on_analytic_gaussian(tmp_path):
    from types import SimpleNamespace
    from production_common import importance_reference
    from scipy.stats import norm
    mean=np.array([.43,.51,.56]);sd=np.array([.09,.12,.1])
    def batch(z,workers):
        lp=np.sum(norm.logpdf(z,loc=mean,scale=sd),axis=1)
        lp[~np.all((z>=0)&(z<=1),axis=1)]=-np.inf
        return lp
    target=SimpleNamespace(runner=SimpleNamespace(events=[]),batch=batch,
                           cost_snapshot=lambda start=0:{'native_histories':0},save_events=lambda *args:None)
    q=StudentMixture([1.],[mean],[np.diag((sd*1.1)**2)],df=7,uniform_weight=.04)
    r=importance_reference(target,q,tmp_path,seed=101,batch_size=1024,min_ess=400,batches=2,max_batches=4)
    truth=np.prod(ndtr((1-mean)/sd)-ndtr(-mean/sd))
    assert r['summary']['status']=='complete'
    assert abs(np.exp(r['summary']['logZ'])-truth)<.04
    assert r['summary']['ess']>400
    assert np.max(abs(r['summary']['weighted_summary']['mean']-mean))<.015
    assert len(r['summary']['batches'])>=2


def test_budget_space_filling_occupies_each_stratum_and_is_paired():
    from production_common import budget_latin_hypercube
    from vpsc_opt.space import ParameterSpace
    from scipy.stats import qmc
    space=ParameterSpace(['a','b','c'],np.zeros(3),np.ones(3))
    plan=budget_latin_hypercube(space,12,17)
    for j in range(3):assert np.array_equal(np.sort(np.floor(plan[:,j]*12).astype(int)),np.arange(12))
    assert np.array_equal(plan[0],qmc.LatinHypercube(3,seed=5017).random(12)[0])
    # Observation noise is intentionally absent from the paired-design protocol.
    assert np.array_equal(plan,budget_latin_hypercube(space,12,17))
    assert not np.array_equal(plan,budget_latin_hypercube(space,12,29))


def test_proposal_serialisation_preserves_density():
    q=StudentMixture([.7,.3,.7,.3,.7,.3],np.tile([.4,.5],(6,1)),np.tile(np.eye(2)*.04,(6,1,1)),df=7,uniform_weight=.04)
    restored=StudentMixture.from_dict(q.serialise())
    z=np.random.default_rng(73).random((100,2))
    assert np.max(abs(q.logpdf(z)-restored.logpdf(z)))<2e-14


def test_frozen_independence_random_walk_mixture_moments():
    q=StudentMixture([1.],[[.43,.53]],[np.diag([.18,.18])**2],df=7,uniform_weight=.05)
    mu=np.array([.47,.53]);sd=np.array([.11,.13])
    def exact(x):return -.5*np.sum(((x-mu)/sd)**2) if np.all((x>=0)&(x<=1)) else -np.inf
    def screen(x):return -.5*np.sum(((x-(mu+.025))/(sd*1.1))**2) if np.all((x>=0)&(x<=1)) else -np.inf
    for mode in ['mh','da']:
        r=independence_sample(exact,screen,q,mu,steps=18000,seed=1131,mode=mode,
                             rw_covariance=np.diag([.09,.1])**2,independence_probability=.5)
        assert np.max(abs(r['samples'][1000:].mean(axis=0)-mu))<.008
        assert .47<np.mean(r['proposal_trace']['component']==0)<.53
        assert np.all((r['samples']>=0)&(r['samples']<=1))


def test_component_conditional_da_detailed_balance():
    from scipy.stats import multivariate_normal
    from production_common import _component_log_stage1,_component_log_stage2
    q=StudentMixture([1.],[[.43,.53]],[np.diag([.18,.18])**2],df=7,uniform_weight=.05)
    x=np.array([.25,.6]);y=np.array([.6,.3])
    exact=lambda z:-.5*np.sum(((z-[.47,.53])/[.11,.13])**2)
    screen=lambda z:-.5*np.sum(((z-[.49,.55])/[.14,.15])**2)
    logpx,logpy=exact(x),exact(y);sx,sy=screen(x),screen(y)
    for mode in ['mh','da']:
        totals=[0.,0.]
        for branch in ['independence','random_walk']:
            if branch=='independence':lf=float(q.logpdf(y)[0]);lr=float(q.logpdf(x)[0])
            else:lf=lr=multivariate_normal.logpdf(y-x,cov=np.eye(2)*.02)
            forward=np.exp(logpx+lf+_component_log_stage1(sx,sy,lr-lf,mode)+_component_log_stage2(logpx,logpy,sx,sy,lr-lf,mode))
            reverse=np.exp(logpy+lr+_component_log_stage1(sy,sx,lf-lr,mode)+_component_log_stage2(logpy,logpx,sy,sx,lf-lr,mode))
            assert abs(forward-reverse)<1e-12*max(forward,reverse)
            totals[0]+=.5*forward;totals[1]+=.5*reverse
        assert np.isclose(totals[0],totals[1],rtol=1e-12)


def test_random_walk_rejects_outside_without_clipping():
    q=StudentMixture([1.],[[.5,.5]],[np.eye(2)*.1],df=7,uniform_weight=.05)
    def exact(z):return 0. if np.all((z>=0)&(z<=1)) else -np.inf
    r=independence_sample(exact,exact,q,np.array([.05,.95]),steps=1200,seed=72,mode='da',
                         rw_covariance=np.eye(2)*.5**2,independence_probability=0.)
    proposed=r['proposal_trace']['proposed_z'];outside=np.any((proposed<0)|(proposed>1),axis=1)
    assert outside.sum()>250
    assert not np.any(r['proposal_trace']['accepted'][outside])
    assert not np.any((proposed==0)|(proposed==1))


def test_native_centered_log_error_risk_is_shift_invariant():
    from production_common import native_centered_log_error_risk
    p=np.array([.2,.5,.3]);delta=np.array([-1.,0.,2.])
    a=native_centered_log_error_risk(delta,np.zeros(3),p)
    b=native_centered_log_error_risk(delta+17,np.zeros(3),p)
    assert np.isclose(a['risk'],.62)
    assert np.isclose(a['risk'],b['risk'])
    assert np.isclose(a['MCSE_delta'],b['MCSE_delta'])
    zero=native_centered_log_error_risk(np.ones(3)*7,np.zeros(3),p)
    assert zero['risk']==0 and zero['MCSE_delta']==0
