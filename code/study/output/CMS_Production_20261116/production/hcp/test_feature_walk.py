"""Independent balance and known-moment tests for feature-coordinate MH/DA."""
from pathlib import Path
import numpy as np
from prepare_hcp import make_config
from hcp_feature_proposal import VoceFeatureMixture


def toy_proposal():
    c=make_config()['case'];t1=[c['full_parameters'][f][3] for f in ['basal','prismatic','pyramidal','twinning']]
    raw=VoceFeatureMixture(c['lower'],c['upper'],t1,[1.],[np.full(12,.4)],[np.eye(12)*.06],uniform_weight=.1)
    raw=VoceFeatureMixture(c['lower'],c['upper'],t1,[1.],raw.transform(np.full(12,.4)),[np.eye(12)*.06],uniform_weight=.1)
    return raw


def test_feature_rw_DA_component_detailed_balance():
    from hcp_feature_walk import feature_walk_log_ratio,da_log_acceptance
    T=toy_proposal();rng=np.random.default_rng(119)
    for _ in range(50):
        x=rng.uniform(.1,.9,12);y=rng.uniform(.1,.9,12)
        lx=-.5*np.sum(((x-.43)/.2)**2);ly=-.5*np.sum(((y-.43)/.2)**2)
        sx=.8*lx+float(np.sin(x).sum());sy=.8*ly+float(np.sin(y).sum())
        qf=T.log_jacobian(y)[0];qr=T.log_jacobian(x)[0]
        ratio=feature_walk_log_ratio(T,x,y)
        assert abs(ratio-(qr-qf))<1e-12
        forward=lx+qf+da_log_acceptance(lx,ly,sx,sy,ratio)
        reverse=ly+qr+da_log_acceptance(ly,lx,sy,sx,-ratio)
        assert abs(forward-reverse)<1e-10


def test_feature_mixed_walk_recovers_beta_moments():
    from hcp_feature_walk import feature_mixture_sample
    T=toy_proposal()
    def exact(z):
        if np.any((np.asarray(z)<=0)|(np.asarray(z)>=1)):return -np.inf
        return float(np.sum(np.log(z)+2*np.log1p(-z)))
    pooled=[]
    for k in range(4):
        r=feature_mixture_sample(exact,lambda z:.7*exact(z),T,np.full(12,.4),steps=6000,seed=119+k,
            mode='da',rw_covariance=np.eye(12)*.012,independence_probability=.5)
        assert r['accepted']>600
        pooled.append(r['samples'][1000:])
    z=np.concatenate(pooled)
    assert np.max(abs(z.mean(axis=0)-.4))<.026
    assert np.max(abs(z.var(axis=0)-.04))<.009


def test_feature_walk_rejects_invalid_feature_domain_without_clipping():
    from hcp_feature_walk import feature_mixture_sample
    T=toy_proposal()
    def exact(z):return 0. if np.all((z>=0)&(z<=1)) else -np.inf
    r=feature_mixture_sample(exact,exact,T,np.full(12,.5),steps=100,seed=713,mode='mh',
        rw_covariance=np.eye(12)*100,independence_probability=0.)
    assert r['accepted']==0
    assert np.all(r['samples']==.5)


def test_feature_chain_driver_preserves_original_density_when_unqualified(tmp_path):
    import pytest
    from types import SimpleNamespace
    from hcp_feature_walk import corrected_feature_chains
    from vpsc_opt.cases import parameter_space
    from vpsc_opt.campaign import ActiveProblem
    from vpsc_opt.likelihood import GaussianObservation
    T=toy_proposal();case=make_config()['case'];case['tasks']=[case['tasks'][0],case['tasks'][-1]]
    space=parameter_space(case);observation=GaussianObservation(np.full(12,.4),np.eye(12)*.17**2)
    class LinearGP:
        def predict(self,z):return np.atleast_2d(z)
    problem=ActiveProblem(case,observation,{'tension_x':LinearGP()},{'tension_x':slice(0,12)})
    class Target:
        runner=SimpleNamespace(events=[])
        calls=0
        def exact(self,z):
            self.calls+=1
            return observation.logpdf(z) if space.valid(z) else -np.inf
        def cost_snapshot(self,start=0):return {'native_evaluations':0}
        def save_events(self,path,start=0):Path(path).write_bytes(b'')
    target=Target();target.space=space
    with pytest.raises(RuntimeError,match='remain unqualified'):
        corrected_feature_chains(target,problem,T,tmp_path/'trial',seed=717,mode='mh',screen_kind='mean',
            batch_steps=20,burn=2,max_extensions=1,workers=2,rw_covariance=np.eye(12)*.012)
    a=np.load(tmp_path/'trial/chains.npz')
    for chain,logs in zip(a['unit_chains'],a['log_density']):
        assert np.max(abs(np.array([target.exact(z) for z in chain])-logs))<1e-12
    old=a['unit_chains'].copy();before=target.calls
    with pytest.raises(RuntimeError,match='remain unqualified'):
        corrected_feature_chains(target,problem,T,tmp_path/'trial',seed=717,mode='mh',screen_kind='mean',
            batch_steps=20,burn=2,max_extensions=2,workers=2,rw_covariance=np.eye(12)*.012)
    a=np.load(tmp_path/'trial/chains.npz')
    assert np.array_equal(a['unit_chains'][:,:20],old)
    assert a['unit_chains'].shape==(4,40,12)
    assert target.calls-before==80
