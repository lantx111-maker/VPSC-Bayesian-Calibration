"""Independent SciPy formula check for every final frozen six-dimensional q."""
import hashlib
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_t

from bcc_case import HERE
from run_bcc import load_reference
from production_common import StudentMixture, save_json


def verify():
    records = []
    paths = [HERE/f'GP_learned_proposal_{seed}'/'frozen_GP_learned_proposal.json' for seed in [20261116,20261117]]
    paths += [HERE/f'reference_{seed}'/'frozen_reference_proposal.json' for seed in [20261116,20261117]]
    extra = HERE/'reference_sigma12_assumed8'/'frozen_reference_proposal.json'
    if extra.exists(): paths.append(extra)
    for index, path in enumerate(paths):
        q = StudentMixture.from_dict(json.loads(path.read_text())); rng = np.random.default_rng(2026111600+index)
        x = np.vstack([q.sample(64, rng), rng.random((64,6)), np.full((1,6), -1.), np.full((1,6), 2.)])
        components = [np.log(w)+multivariate_t.logpdf(x, loc=mu, shape=C, df=q.df)
                      for w, mu, C in zip(q.weights, q.means, q.covariances)]
        components.append(np.where(np.all((x>=0)&(x<=1), axis=1), np.log(q.uniform_weight), -np.inf))
        independent = logsumexp(np.asarray(components), axis=0)
        error = float(np.max(abs(independent-q.logpdf(x))))
        assert error < 1e-9 and abs(np.sum(q.weights)+q.uniform_weight-1) < 1e-12
        records.append({'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'components': len(q.weights), 'df': q.df, 'effective_Student_weights': q.weights,
            'uniform_weight': q.uniform_weight, 'dimension': q.d, 'test_points': len(x),
            'SciPy_logpdf_max_absolute_error': error, 'passed': True,
            'normalisation': 'Finite positive mixture of normalised full-space multivariate Student densities and unit-volume uniform density; weights sum to1. No truncation normaliser.'})
    for seed in [20261116,20261117]:
        ref = load_reference(seed)
        error = float(np.max(abs(ref['proposal'].logpdf(ref['z'])-ref['logq'])))
        assert error < 1e-10
        records.append({'reference_noise_seed': seed, 'retained_population': len(ref['z']),
            'frozen_reference_logq_recomputation_max_error': error, 'passed': True})
    auxiliary = HERE/'reference_sigma12_assumed8'/'reference_population.npz'
    if auxiliary.exists():
        a = np.load(auxiliary); q = StudentMixture.from_dict(json.loads(extra.read_text()))
        error = float(np.max(abs(q.logpdf(a['z'])-a['logq'])))
        assert error < 1e-10
        records.append({'reference_target': 'sigma12_assumed8', 'retained_population': len(a['z']),
            'frozen_reference_logq_recomputation_max_error': error, 'passed': True})
    save_json(HERE/'frozen_proposal_density_checks.json', {'passed': True, 'native_calls': 0,
        'checks': records, 'method': 'Independent scipy.stats.multivariate_t component formula and logsumexp; density verification includes points outside the prior. All q are full-space known normalised densities; targets are zero outside prior.'})
    print('Frozen six-dimensional density checks passed:', len(records), flush=True)


if __name__ == '__main__':
    verify()
