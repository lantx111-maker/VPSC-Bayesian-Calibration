"""Check the shared observations and FCC two/three-coefficient correlation."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def correlation(z, weights):
    weights = weights / weights.sum()
    residual = z - weights @ z
    covariance = residual.T @ (weights[:, None]*residual)
    return float(covariance[0, 1] / np.sqrt(covariance[0, 0]*covariance[1, 1]))


def main():
    new = ROOT / 'production/fcc/noise_20261116'
    old = ROOT / 'manuscript/benchmarks/fcc'
    new_case = json.loads((new / 'case.json').read_text())
    old_case = json.loads((old / 'analysis_case.json').read_text())
    with np.load(new / 'observations.npz') as a, np.load(old / 'reference_posteriors.npz') as b:
        pairs = [('observation', a['values'], b['all_noisy_observation']),
                 ('covariance', a['covariance'], b['all_noisy_covariance']),
                 ('generating_response', a['generating_responses'], b['all_noiseless_observation'])]
        differences = {}
        for name, x, y in pairs:
            np.testing.assert_array_equal(x, y)
            differences[name + '_max_abs_difference'] = float(np.max(abs(x-y)))
        old_correlation = correlation(b['z'], b['all_noisy_probability'])
    with np.load(new / 'continuous_reference/reference_population.npz') as a:
        new_correlation = correlation(a['z'], a['weights'])
    common_keys = sorted(set(new_case) & set(old_case))
    equal_keys = [key for key in common_keys if new_case[key] == old_case[key]]
    different_keys = [key for key in common_keys if new_case[key] != old_case[key]]
    for key in ('full_parameters', 'neff', 'tasks', 'stress_noise', 'stress_samples',
                'strain_steps', 'tolerances', 'retry_iteration_limits', 'tau_ref_MPa'):
        assert key in equal_keys
    files = [new / 'case.json', new / 'observations.npz', old / 'analysis_case.json',
             old / 'reference_posteriors.npz', new / 'continuous_reference/reference_population.npz']
    record = {'scope': 'Identically observed FCC discrete two-coefficient and continuous three-coefficient targets',
              'native_calls': 0, **differences, 'shared_equal_case_fields': equal_keys,
              'shared_differing_case_fields': different_keys,
              'discrete_two_coefficient_tau0_tau1_correlation': old_correlation,
              'continuous_three_coefficient_tau0_tau1_correlation': new_correlation,
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (ROOT / 'verification/fcc_dimension_comparison_inputs.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'max_observation_difference': differences['observation_max_abs_difference'],
                      'two_coefficient_correlation': old_correlation,
                      'three_coefficient_correlation': new_correlation}, indent=2))


if __name__ == '__main__':
    main()
