"""Mechanism information, centred posterior risk and honest chain diagnostics."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm, rankdata


def normalised_weights(weights):
    w = np.asarray(weights, float)
    if w.ndim != 1 or np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError("Finite nonnegative weights with positive total required")
    return w/w.sum()


def conditional_information(sensitivity, group, rtol=1e-8):
    s = np.asarray(sensitivity, float)
    other = [j for j in range(s.shape[1]) if j not in group]
    a = s[:, group]
    residual = a-s[:,other]@np.linalg.pinv(s[:,other], rcond=rtol)@a if other else a
    return residual.T@residual


def log_risk(covariance, weights, centered=True):
    k = np.asarray(covariance, float); p = normalised_weights(weights)
    return max(float(.5*(p@np.diag(k)-(p@k@p if centered else 0.))), 0.)


def query_decrement(h, query_cov, weights, summary=None, centered=True):
    h = np.asarray(h, float); p = normalised_weights(weights)
    hc = h-p@h if centered else h
    f = cho_factor(np.asarray(query_cov), lower=True)
    dr = .5*np.einsum('i,ij,ji->', p, hc, cho_solve(f, hc.T))
    dm = None
    if summary is not None:
        psi = np.asarray(summary); psi = psi-p@psi
        b = psi.T@(p[:,None]*h)
        dm = b@cho_solve(f, b.T)
    return max(float(dr), 0.), dm


def quadratic_log_moments(gradient, response_covariance, precision):
    b = np.asarray(gradient); k = np.asarray(response_covariance); P = np.asarray(precision)
    n = len(b)
    mean = -.5*np.einsum('ab,iba->i', P, k[np.arange(n), np.arange(n)])
    linear = np.einsum('ia,ijab,jb->ij', b, k, b)
    quadratic = .5*np.einsum('ab,ijbc,cd,jida->ij', P, k, P, k)
    return mean, linear+quadratic


def weak_summary(z, information, group, weights):
    z = np.asarray(z); p = normalised_weights(weights)
    eig, basis = np.linalg.eigh(information)
    tol = 1e-8*max(1., eig[-1])
    # Include the whole eigenvalue cluster at the cutoff/fallback boundary.
    selected = eig <= max(1., eig[0])+tol
    u = (z[:,group]-p@z[:,group])@basis[:,selected]
    psi = np.column_stack([u, np.sum(u*u, axis=1)])
    psi -= p@psi
    cov = psi.T@(p[:,None]*psi)
    weight = np.linalg.inv(cov+1e-10*np.eye(psi.shape[1]))/psi.shape[1]
    return psi, weight, eig


def _rhat(x):
    m, n = x.shape
    W = np.mean(np.var(x, axis=1, ddof=1))
    if W <= 1e-30:
        return np.inf
    B = n*np.var(x.mean(axis=1), ddof=1)
    return np.sqrt(((n-1)/n*W+B/n)/W)


def _ess(x):
    m, n = x.shape
    W = np.mean(np.var(x, axis=1, ddof=1))
    varplus = (n-1)/n*W+np.var(x.mean(axis=1), ddof=1)
    if W <= 1e-30 or varplus <= 1e-30:
        return 0.
    centered = x-x.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, n=2**int(np.ceil(np.log2(2*n))))
    acov = np.fft.irfft(fft*np.conj(fft), axis=1)[:,:n]/n
    rho = 1-(W-acov.mean(axis=0))/varplus; rho[0] = 1.
    pairs = []
    for j in range(0, n-1, 2):
        val = rho[j]+rho[j+1]
        if val < 0:
            break
        pairs.append(min(val, pairs[-1]) if pairs else val)
    tau = max(1., -1+2*sum(pairs))
    return float(min(m*n, m*n/tau))


def chain_diagnostics(chains):
    chains = np.asarray(chains, float)
    if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[1] < 8 or not np.all(np.isfinite(chains)):
        return {'converged': False, 'rhat_max': None, 'ess_min': 0., 'reason': 'Need >=2 finite chains of >=8 draws'}
    half = chains.shape[1]//2
    split = np.concatenate([chains[:,:half], chains[:,-half:]], axis=0)
    rhats, bulk, tail = [], [], []
    for j in range(split.shape[2]):
        x = split[:,:,j]
        ranks = rankdata(x.ravel()).reshape(x.shape)
        ranked = norm.ppf((ranks-.375)/(x.size+.25))
        fold_ranks = rankdata(abs(x-np.median(x)).ravel()).reshape(x.shape)
        folded = norm.ppf((fold_ranks-.375)/(x.size+.25))
        rhats.append(max(_rhat(ranked), _rhat(folded)))
        bulk.append(_ess(ranked))
        tail.append(min(_ess((x <= np.quantile(x,.05)).astype(float)),
                        _ess((x >= np.quantile(x,.95)).astype(float))))
    maximum = max(rhats); minimum = min(bulk+tail)
    return {'converged': bool(maximum < 1.01 and minimum >= 400),
            'rhat_max': float(maximum) if np.isfinite(maximum) else None,
            'ess_min': float(minimum), 'rhat': [float(a) if np.isfinite(a) else None for a in rhats],
            'bulk_ess': bulk, 'tail_ess': tail, 'criterion': 'rank/folded split R-hat <1.01 and bulk/tail ESS >=400'}
