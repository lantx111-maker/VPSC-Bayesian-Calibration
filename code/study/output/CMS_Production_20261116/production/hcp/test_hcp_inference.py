"""Small analytic checks for the HCP-specific continuous proposal."""
import numpy as np
from hcp_inference import LogitStudentMixture
from production_common import importance_weights, independence_sample


def test_known_logit_density_normalises_and_has_uniform_support():
    q=LogitStudentMixture([1.],[[.2,-.3]],[np.array([[1.8,.3],[.3,2.1]])],df=7,uniform_weight=.03)
    rng=np.random.default_rng(735);z=q.sample(120000,rng)
    w,ess,logz=importance_weights(np.zeros(len(z)),q.logpdf(z))
    assert abs(np.exp(logz)-1)<.02
    assert ess>15000
    assert np.max(abs(w@z-.5))<.012
    assert np.isfinite(q.logpdf([[0.,.5],[1.,.5]])).all()


def test_logit_da_recovers_bounded_beta_target():
    q=LogitStudentMixture([1.],[[0.,0.]],[np.eye(2)*2.8],uniform_weight=.03)
    def exact(z):return float(2*np.log(z[0])+3*np.log1p(-z[0])+np.log(z[1])+np.log1p(-z[1]))
    def screen(z):return exact(z)*.8
    r=independence_sample(exact,screen,q,[.4,.5],steps=24000,seed=89,mode='da')
    assert np.max(abs(r['samples'][1000:].mean(axis=0)-[3/7,.5]))<.018
    assert r['accepted']>5000


def test_independent_gp_normaliser_against_analytic_gaussian(tmp_path):
    from types import SimpleNamespace
    from scipy.special import ndtr
    from scipy.stats import qmc
    from vpsc_opt.likelihood import GaussianObservation
    from hcp_gp_reference import qualify_gp_posterior
    class Space:
        d=2
        def valid(self,z):return bool(np.all((np.asarray(z)>=0)&(np.asarray(z)<=1)))
        def design(self,n,seed):return qmc.LatinHypercube(2,seed=seed).random(n)
    class Problem:
        space=Space();weights=np.ones(1)
        observation=GaussianObservation([.4,.55],np.diag([.12,.13])**2)
        gps={'toy':SimpleNamespace(x=np.random.default_rng(4).random((16,2)))}
        def predictions(self,z):return np.atleast_2d(z)[:,None,:]
        def loglike(self,z):return self.observation.logpdf(z) if self.space.valid(z) else -np.inf
    result=qualify_gp_posterior(Problem(),tmp_path/'analytic_GP',seed=127,max_batches=4,batch_size=4096)
    normaliser=np.prod(ndtr((1-np.array([.4,.55]))/[.12,.13])-ndtr(-np.array([.4,.55])/[.12,.13]))
    assert result['summary']['status']=='complete'
    assert abs(np.exp(result['summary']['logZ'])-normaliser)<.025
    assert np.max(abs(np.asarray(result['summary']['summary']['mean'])-[.4,.55]))<.012


def test_conditional_voce_map_jacobian_and_known_density():
    from hcp_feature_proposal import VoceFeatureMixture
    from prepare_hcp import make_config
    c=make_config()['case'];t1=[c['full_parameters'][f][3] for f in ['basal','prismatic','pyramidal','twinning']]
    q=VoceFeatureMixture(c['lower'],c['upper'],t1,[1.],[np.full(12,.5)],[np.eye(12)*.07],uniform_weight=.12)
    rng=np.random.default_rng(713);points=rng.uniform(.03,.97,(30,12))
    assert np.max(abs(q.inverse(q.transform(points))-points))<1e-12
    for z in points:
        J=np.column_stack([(q.transform(z+np.eye(12)[j]*1e-6)[0]-q.transform(z-np.eye(12)[j]*1e-6)[0])/2e-6 for j in range(12)])
        assert np.max(abs(q.transformation_jacobian(z)-J))<1e-7
        assert abs(np.linalg.slogdet(J)[1]-q.log_jacobian(z)[0])<1e-7
    z=q.sample(100000,rng);valid=np.all((z>=0)&(z<=1),axis=1)
    logp=np.where(valid,0.,-np.inf);w,ess,logZ=importance_weights(logp,q.logpdf(z))
    assert abs(np.exp(logZ)-1)<.025
    assert ess>9000
    assert np.max(abs(w@z-.5))<.015
