"""Numerical contracts with closed-form expectations independent of the implementation."""
import numpy as np
import pytest


def test_shared_texture_mixture_stacks_paths_before_marginalising():
    from vpsc_opt.likelihood import GaussianObservation, mixture_loglike
    obs = GaussianObservation(np.array([1., 1.]), np.eye(2))
    value, responsibility = mixture_loglike(obs, np.array([[1., 1.], [-1., -1.]]), [.5, .5])
    assert value == pytest.approx(-np.log(2*np.pi) + np.log(.5 + .5*np.exp(-4)))
    assert responsibility[0] == pytest.approx(1/(1+np.exp(-4)))


def test_gaussian_covariance_normalisation_and_gradient():
    from vpsc_opt.likelihood import GaussianObservation
    obs = GaussianObservation([2., 0.], [[4., 0.], [0., 1.]])
    assert obs.logpdf([0., 0.]) == pytest.approx(-.5 - np.log(4*np.pi))
    np.testing.assert_allclose(obs.gradient([0., 0.]), [.5, 0.])
    with pytest.raises(ValueError):
        GaussianObservation([0., 0.], [[1., 2.], [2., 1.]])


def test_conditional_group_information_resolves_compensation():
    from vpsc_opt.diagnostics import conditional_information
    assert conditional_information(np.array([[20., 20.]]), [0])[0, 0] == pytest.approx(0., abs=1e-12)
    assert conditional_information(np.array([[20., 20.], [10., -10.]]), [0])[0, 0] == pytest.approx(320.)


def test_block_gp_matches_single_point_conditioning_with_correlated_outputs():
    from vpsc_opt.gp import BlockGP
    B = np.array([[2., .5], [.5, 1.]])
    gp = BlockGP(length_scale=[1.], nugget=1e-8).fit([[0.]], [[1., 2.]], output_cov=B, optimise=False)
    k = (1 + np.sqrt(5) + 5/3)*np.exp(-np.sqrt(5))
    np.testing.assert_allclose(gp.covariance([[1.]], [[1.]])[0, 0], (1-k*k/(1+1e-8))*B)
    np.testing.assert_allclose(gp.predict([[0.]])[0], [1., 2.], atol=1e-7)


def test_centered_query_risk_decrement_and_close_fit_audit():
    from vpsc_opt.diagnostics import log_risk, query_decrement, quadratic_log_moments
    assert log_risk([[2., 1.], [1., 2.]], [.5, .5]) == pytest.approx(.25)
    dr, dm = query_decrement([[1.], [0.]], [[2.]], [.5, .5], np.array([[-1.], [1.]]))
    assert dr == pytest.approx(.0625)
    assert dm[0, 0] == pytest.approx(.125)
    mean, cov = quadratic_log_moments(np.zeros((2, 1)), np.array([[[[.01]], [[0.]]], [[[0.]], [[.04]]]]), np.eye(1))
    np.testing.assert_allclose(mean, [-.005, -.02])
    np.testing.assert_allclose(cov, np.diag([.00005, .0008]))
    audited = log_risk(cov, [.5, .5]) + .5*np.var(mean)
    assert audited == pytest.approx(43*.1**4/32)


def test_delayed_acceptance_preserves_finite_target_with_asymmetric_proposal():
    from vpsc_opt.inference import da_probabilities
    pi = np.array([.2, .3, .5]); surrogate = np.array([.5, .1, .4])
    q = np.array([[.2, .5, .3], [.1, .2, .7], [.4, .2, .4]])
    transition = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i != j:
                a, b = da_probabilities(np.log(pi[i]), np.log(pi[j]), np.log(surrogate[i]), np.log(surrogate[j]), np.log(q[i,j]), np.log(q[j,i]))
                transition[i,j] = q[i,j]*a*b
        transition[i,i] = 1-transition[i].sum()
    np.testing.assert_allclose(pi[:,None]*transition, pi[None,:]*transition.T, atol=1e-14)
    np.testing.assert_allclose(pi@transition, pi, atol=1e-14)


def test_da_sampler_corrects_biased_surrogate_without_mutation():
    from vpsc_opt.inference import delayed_acceptance
    exact = lambda x: -.5*x[0]**2
    approximate = lambda x: -.5*(x[0]-1.)**2
    result = delayed_acceptance(exact, approximate, [0.], 16000, np.array([[1.]]), seed=22)
    samples = result['samples'][2000:, 0]
    assert abs(samples.mean()) < .10
    assert abs(samples.var()-1) < .15
    assert result['exact_calls'] < 16001


def test_sampler_respects_external_computational_budget():
    from vpsc_opt.inference import delayed_acceptance
    calls=[]
    def stop():
        calls.append(1)
        return len(calls)>3
    result=delayed_acceptance(lambda x:-x[0]**2,lambda x:-x[0]**2,[0.],100,[[1.]],stop=stop)
    assert result['iterations']==3


def test_diagnostics_flag_nonmixing_and_stuck_chains():
    from vpsc_opt.diagnostics import chain_diagnostics
    stuck = chain_diagnostics(np.zeros((4, 100, 2)))
    assert not stuck['converged']
    assert stuck['ess_min'] == 0
    rng = np.random.default_rng(55)
    good = chain_diagnostics(rng.normal(size=(4, 1000, 2)))
    assert good['rhat_max'] < 1.02
    assert good['ess_min'] > 1500
    shifted = rng.normal(size=(4, 1000, 1)) + np.arange(4)[:, None, None]*5
    assert chain_diagnostics(shifted)['rhat_max'] > 1.1


def test_parameter_space_constraints_are_respected_in_design_and_prior():
    from vpsc_opt.space import ParameterSpace
    space = ParameterSpace(['t0','t1','h0','h1'], [.5,.3,2.,.05], [1.5,3.,15.,2.], [(2,3)])
    z = space.design(64, seed=3)
    theta = space.physical(z)
    assert np.all(theta[:,2] >= theta[:,3])
    assert np.isneginf(space.logprior([1.1, .5, .5, .5]))
    np.testing.assert_allclose(space.unit(space.physical(z)), z)


def test_original_solver_sensitivity_audit_has_independent_linear_jacobian():
    from vpsc_opt.audit import compare_sensitivities
    exact=lambda z:np.array([2*z[0]+z[1],z[0]-3*z[1]])
    result=compare_sensitivities(exact,exact,np.array([.4,.4]),np.eye(2),{'u':[0],'v':[1]},
                                 valid=lambda z:z[0]>=z[1],step=1e-3)
    np.testing.assert_allclose(result['original_jacobian'],[[2.,1.],[1.,-3.]],atol=1e-10)
    assert result['relative_whitened_jacobian_error']<1e-10
    assert result['original_group_eigenvalues']['u'][0]==pytest.approx(4.9)
