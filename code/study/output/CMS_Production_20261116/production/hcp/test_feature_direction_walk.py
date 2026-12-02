"""Singular conditional balance, known12D moments and immutable-resume checks."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from test_feature_walk import toy_proposal


def test_rank_one_DA_balance_uses_full_feature_jacobian():
    from hcp_feature_direction_walk import direction_log_ratio, da_log_acceptance
    transform = toy_proposal()
    rng = np.random.default_rng(6177)
    basis, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    for i in range(60):
        x = rng.uniform(.2, .8, 12)
        eta = transform.transform(x)[0]
        direction = basis[:, i % 12]
        delta = rng.uniform(-.04, .04)
        y = transform.inverse(eta + delta * direction)[0]
        assert np.all((y > 0) & (y < 1))
        lx, ly = -.5 * np.sum((x - .4)**2), -.5 * np.sum((y - .4)**2)
        sx, sy = .6 * lx + np.sin(3*x).sum(), .6 * ly + np.sin(3*y).sum()
        jx, jy = transform.log_jacobian(np.vstack([x, y]))
        ratio = direction_log_ratio(transform, x, y)
        assert abs(ratio - (jx - jy)) < 1e-12
        # Conditional line density is pi_z(T^-1(eta))/|J_T|; the scalar
        # symmetric Gaussian and 1/12 direction probability cancel.
        forward = lx - jx + da_log_acceptance(lx, ly, sx, sy, ratio)
        reverse = ly - jy + da_log_acceptance(ly, lx, sy, sx, -ratio)
        assert abs(forward - reverse) < 1e-10


@pytest.mark.parametrize('mode', ['mh', 'da'])
def test_single_direction_mixture_recovers_twelve_beta_moments(mode):
    from hcp_feature_direction_walk import direction_mixture_sample
    proposal = toy_proposal()
    def exact(z):
        if np.any((np.asarray(z) <= 0) | (np.asarray(z) >= 1)):
            return -np.inf
        return float(np.sum(np.log(z) + 2*np.log1p(-z)))
    pooled = []
    for k in range(4):
        result = direction_mixture_sample(exact, lambda z: .7*exact(z), proposal,
            np.full(12, .4), steps=8000, seed=9916+k, mode=mode,
            eigenvalues=np.full(12, .012), eigenvectors=np.eye(12), independence_probability=.5)
        pooled.append(result['samples'][1000:])
    z = np.concatenate(pooled)
    assert np.max(abs(z.mean(axis=0) - .4)) < .025
    assert np.max(abs(z.var(axis=0) - .04)) < .009
    covariance = np.cov(z.T, bias=True)
    assert np.max(abs(covariance - np.diag(np.diag(covariance)))) < .008


def test_invalid_single_direction_draws_are_rejected_without_clipping_or_native_call():
    from hcp_feature_direction_walk import direction_mixture_sample
    proposal = toy_proposal()
    seen = []
    def exact(z):
        assert np.all((z >= 0) & (z <= 1))
        seen.append(np.asarray(z).copy())
        return 0.
    result = direction_mixture_sample(exact, exact, proposal, np.full(12, .5), steps=300,
        seed=7161, mode='mh', eigenvalues=np.full(12, 100.), eigenvectors=np.eye(12),
        independence_probability=0.)
    trace = result['proposal_trace']
    invalid = np.any((trace['proposed_feature_coordinates'] < 0) | (trace['proposed_feature_coordinates'] > 1), axis=1)
    assert invalid.sum() > 250
    assert not np.any(trace['accepted'][invalid])
    assert np.all(trace['proposed_z'][invalid] == -1)
    assert len(seen) == 1 + (~invalid).sum()


def test_driver_resume_is_bitwise_and_rejects_frozen_direction_changes(tmp_path):
    from hcp_feature_direction_walk import corrected_direction_chains
    from prepare_hcp import make_config
    from vpsc_opt.cases import parameter_space
    from vpsc_opt.campaign import ActiveProblem
    from vpsc_opt.likelihood import GaussianObservation
    proposal = toy_proposal()
    case = make_config()['case']
    case['tasks'] = [case['tasks'][0], case['tasks'][-1]]
    space = parameter_space(case)
    observation = GaussianObservation(np.full(12, .4), np.eye(12)*.17**2)
    class LinearGP:
        def predict(self, z):
            return np.atleast_2d(z)
    problem = ActiveProblem(case, observation, {'tension_x': LinearGP()}, {'tension_x': slice(0, 12)})
    class Target:
        runner = SimpleNamespace(events=[])
        def exact(self, z):
            return observation.logpdf(z) if space.valid(z) else -np.inf
        def cost_snapshot(self, start=0):
            return {'native_evaluations': 0}
        def save_events(self, path, start=0):
            Path(path).write_bytes(b'')
    target = Target()
    target.space = space
    kwargs = dict(seed=8113, mode='mh', screen_kind='mean', batch_steps=20, burn=2,
        workers=2, eigenvalues=np.full(12, .012), eigenvectors=np.eye(12),
        frozen_contract={'fixture_screen': 'fixed'})
    for extensions in (1, 2):
        with pytest.raises(RuntimeError, match='remain unqualified'):
            corrected_direction_chains(target, problem, proposal, tmp_path/'resumed', max_extensions=extensions, **kwargs)
    with pytest.raises(RuntimeError, match='remain unqualified'):
        corrected_direction_chains(target, problem, proposal, tmp_path/'fresh', max_extensions=2, **kwargs)
    resumed, fresh = np.load(tmp_path/'resumed/chains.npz'), np.load(tmp_path/'fresh/chains.npz')
    np.testing.assert_array_equal(resumed['unit_chains'], fresh['unit_chains'])
    np.testing.assert_array_equal(resumed['log_density'], fresh['log_density'])
    changed = {**kwargs, 'eigenvalues': np.full(12, .013)}
    with pytest.raises(RuntimeError, match='Frozen kernel identity changed'):
        corrected_direction_chains(target, problem, proposal, tmp_path/'resumed', max_extensions=3, **changed)
    changed = {**kwargs, 'batch_steps': 40}
    with pytest.raises(RuntimeError, match='Frozen kernel identity changed'):
        corrected_direction_chains(target, problem, proposal, tmp_path/'resumed', max_extensions=3, **changed)
