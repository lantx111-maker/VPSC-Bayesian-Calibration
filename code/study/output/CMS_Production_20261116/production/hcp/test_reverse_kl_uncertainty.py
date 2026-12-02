"""Two-stage GP-IS/resampling reverse-KL MCSE versus analytic Beta truth."""
import numpy as np
from scipy.special import betaln,digamma,logsumexp
from hcp_reverse_kl import two_stage_reverse_kl


def test_beta_target_total_mcse_includes_importance_and_resampling_noise():
    rng=np.random.default_rng(20261116);estimates=[];variances=[];coverage=[]
    ag,bg,ae,be=3.,5.,4.,3.;N=4096;M=512
    truth=betaln(ae,be)-betaln(ag,bg)+(ag-ae)*(digamma(ag)-digamma(ag+bg))+(bg-be)*(digamma(bg)-digamma(ag+bg))
    for _ in range(600):
        x=rng.random(N);gp=(ag-1)*np.log(x)+(bg-1)*np.log1p(-x)-betaln(ag,bg)
        exact=(ae-1)*np.log(x)+(be-1)*np.log1p(-x)-betaln(ae,be)
        weights=np.exp(gp-logsumexp(gp));ids=rng.choice(N,M,p=weights)
        result=two_stage_reverse_kl(gp[ids]-exact[ids],weights[ids],N,0.,logsumexp(gp)-np.log(N),0.)
        estimates.append(result['reverse_KL']);variances.append(result['total_variance_delta'])
        coverage.append(abs(result['reverse_KL']-truth)<=1.96*result['total_MCSE_delta'])
    assert abs(np.mean(estimates)-truth)<.02
    assert .82<np.var(estimates,ddof=1)/np.mean(variances)<1.18
    assert .90<np.mean(coverage)<.985


def test_negative_resampled_gp_variance_is_retained_and_flagged():
    result=two_stage_reverse_kl(np.zeros(10),np.full(10,.0001),100,2.,1.,.2)
    assert result['GP_importance_variance_raw']<0
    assert result['GP_importance_variance_used']==0
    assert result['GP_importance_variance_estimate_negative']
    assert not result['total_MCSE_reliable']
