"""Frozen-target Metropolis and two-stage delayed-acceptance kernels."""
import numpy as np


def da_probabilities(log_exact, log_exact_new, log_approx, log_approx_new, log_q_forward=0., log_q_reverse=0.):
    a = np.exp(min(0., log_approx_new-log_approx+log_q_reverse-log_q_forward))
    b = np.exp(min(0., log_exact_new-log_exact+log_approx-log_approx_new))
    return float(a), float(b)


def delayed_acceptance(exact, approximate, initial, steps, proposal_cov, seed=0, prior_jump=0.,
                       valid=None, max_seconds=None, stop=None):
    """Symmetric Gaussian / unit-box independence mixture; reject outside support.

    `prior_jump` is uniform on the entire unit box, not on a fitted posterior.
    Its mixture with the Gaussian is symmetric for valid states. Adaptation is
    deliberately absent. Cache policy belongs to the supplied exact function.
    """
    import time
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    current = np.asarray(initial, float).copy()
    d = len(current)
    root = np.linalg.cholesky(np.asarray(proposal_cov))
    approx_current = float(approximate(current)); exact_current = float(exact(current))
    if not np.isfinite(approx_current) or not np.isfinite(exact_current):
        raise ValueError("Initial state must have finite exact and approximate density")
    samples, logs = [], []
    stage1 = stage2 = 0; calls = 1
    for _ in range(steps):
        if stop is not None and stop():
            break
        if max_seconds is not None and time.perf_counter()-started >= max_seconds:
            break
        new = rng.random(d) if rng.random() < prior_jump else current+root@rng.normal(size=d)
        if valid is None or valid(new):
            approximate_new = float(approximate(new))
            log_a = approximate_new-approx_current
            if np.isfinite(approximate_new) and np.log(rng.random()) < min(0., log_a):
                stage1 += 1
                exact_new = float(exact(new)); calls += 1
                log_b = exact_new-exact_current+approx_current-approximate_new
                if np.isfinite(exact_new) and np.log(rng.random()) < min(0., log_b):
                    current = new; approx_current = approximate_new; exact_current = exact_new
                    stage2 += 1
        samples.append(current.copy()); logs.append(exact_current)
    if not samples:
        raise ValueError("No MCMC iterations completed within budget")
    return {'samples': np.asarray(samples), 'log_density': np.asarray(logs), 'exact_calls': calls,
            'stage1_accepted': stage1, 'stage2_accepted': stage2, 'iterations': len(samples),
            'seconds': time.perf_counter()-started}


def metropolis(logdensity, initial, steps, proposal_cov, seed=0, prior_jump=0., valid=None):
    # One-stage MH is DA with a constant first-stage density on the valid domain.
    return delayed_acceptance(logdensity, lambda z: 0., initial, steps, proposal_cov,
                              seed=seed, prior_jump=prior_jump, valid=valid)
