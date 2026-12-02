"""Cache-free GP means and common-proposal posterior metrics.

The integration formulas apply when native and GP targets are evaluated on
the same saved, known-proposal population (the FCC/BCC production controls).
For HCP's separately normalised GP integration, reuse the response evaluator
and centred native risk, then retain its separate normaliser/uncertainty rules.
"""
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp


def saved_gp_mean_log_density(directory, epoch, tasks, z, observed, covariance,
                              gp_class, batch_size=4096):
    """Load frozen GP hyperparameters and evaluate Gaussian mean-response density.

    Tasks must have the same order as the stacked observation vector. Saved
    production arrays use `query_NN_TASK_gp.npz`; response units remain those
    of the saved observation/covariance. No solver or backend is imported.
    """
    directory = Path(directory)
    gps = []
    for task in tasks:
        with np.load(directory / f'query_{epoch:02d}_{task}_gp.npz') as a:
            gp = gp_class(length_scale=a['length_scale'], nugget=float(a['nugget'])).fit(
                a['x'], a['y'], output_cov=a['output_covariance'], optimise=False)
        gps.append(gp)
    observed, z = np.asarray(observed), np.asarray(z)
    factor = cho_factor(covariance, lower=True)
    precision = cho_solve(factor, np.eye(len(observed)))
    normalisation = -.5 * (len(observed) * np.log(2 * np.pi) +
                           2 * np.log(np.diag(factor[0])).sum())
    chunks = []
    for start in range(0, len(z), batch_size):
        states = z[start:start + batch_size]
        prediction = np.concatenate([gp.predict(states) for gp in gps], axis=1)
        residual = observed[None, None, :] - prediction[:, None, :]
        quadratic = np.einsum('nki,ij,nkj->nk', residual, precision, residual)
        lp = logsumexp(-.5 * quadratic + normalisation, axis=1)
        lp[np.any((states < 0) | (states > 1), axis=1)] = -np.inf
        chunks.append(lp)
    return np.concatenate(chunks)


def importance_weights(log_density, log_proposal):
    log_weight = np.asarray(log_density) - np.asarray(log_proposal)
    normaliser = logsumexp(log_weight)
    weights = np.exp(log_weight - normaliser)
    return weights, float(1 / (weights @ weights)), float(normaliser - np.log(len(weights)))


def centered_native_risk(log_native, log_gp, native_weights):
    """Half the native-weighted centred log-error variance and its IS MCSE."""
    p = np.asarray(native_weights, float)
    p = p / p.sum()
    finite = np.isfinite(log_native) & np.isfinite(log_gp)
    if np.any((p > 0) & ~finite):
        return {'risk': np.inf, 'MCSE': None, 'finite_on_native_support': False}
    delta = np.zeros(len(p))
    delta[finite] = np.asarray(log_native)[finite] - np.asarray(log_gp)[finite]
    centered = delta - p @ delta
    variance = float(p @ (centered ** 2))
    influence = p * (centered ** 2 - variance)
    return {'risk': .5 * variance,
            'MCSE': float(.5 * np.sqrt(len(p) / (len(p) - 1) * np.sum(influence ** 2))),
            'finite_on_native_support': True}


def common_proposal_metrics(log_native, log_gp, log_proposal, native_weights):
    """Recompute the executed common-population KL/risk and precision rules."""
    log_native, log_gp = np.asarray(log_native), np.asarray(log_gp)
    p = np.asarray(native_weights, float)
    q, ess_gp, logz_gp = importance_weights(log_gp, log_proposal)
    p_check, ess_native, logz_native = importance_weights(log_native, log_proposal)
    np.testing.assert_allclose(p, p_check, rtol=1e-12, atol=1e-15)
    finite = np.isfinite(log_native) & np.isfinite(log_gp)
    delta = np.zeros(len(p))
    delta[finite] = log_native[finite] - log_gp[finite]
    forward_mean, reverse_mean = float(p @ delta), float(q @ (-delta))
    forward = forward_mean + logz_gp - logz_native
    reverse = reverse_mean + logz_native - logz_gp
    f_influence = p * (delta - forward_mean - 1) + q
    r_influence = q * (-delta - reverse_mean - 1) + p
    factor = len(p) / (len(p) - 1)
    risk = centered_native_risk(log_native, log_gp, p)
    n = len(p); halves = []
    for sl in [slice(0, n // 2), slice(n // 2, n)]:
        _, gp_ess, gp_logz = importance_weights(log_gp[sl], np.asarray(log_proposal)[sl])
        halves.append({'GP_ESS': gp_ess, 'GP_logZ': gp_logz})
    reliable = (ess_native >= 400 and ess_gp >= 400 and
                min(r['GP_ESS'] for r in halves) >= 400 / 3 and
                abs(halves[0]['GP_logZ'] - halves[1]['GP_logZ']) < .2)
    return {'KL_native_to_GPmean': float(forward),
            'KL_native_to_GPmean_MCSE': float(np.sqrt(factor * np.sum(f_influence ** 2))),
            'KL_GPmean_to_native': float(reverse),
            'KL_GPmean_to_native_MCSE': float(np.sqrt(factor * np.sum(r_influence ** 2))),
            'native_posterior_centered_log_error_risk': risk['risk'],
            'native_posterior_centered_log_error_risk_MCSE': risk['MCSE'],
            'surrogate_IS_ESS': ess_gp,
            'KL_reliable': bool(reliable),
            'native_posterior_centered_log_error_risk_reliable': bool(ess_native >= 400 and risk['finite_on_native_support']),
            'GP_half_ESS': [r['GP_ESS'] for r in halves],
            'GP_half_logZ_difference': abs(halves[0]['GP_logZ'] - halves[1]['GP_logZ'])}
