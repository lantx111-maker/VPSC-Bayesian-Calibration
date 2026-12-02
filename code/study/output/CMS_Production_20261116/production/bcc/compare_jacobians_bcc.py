"""Posthoc frozen-GP/native sensitivity comparison; no native solver interface.

The stored native matrices are ALREADY observation-whitened, as recorded in
bcc_case.sensitivity. The frozen GP uses exactly the same coordinates, states,
clipped finite-difference endpoints, response order and covariance factor.
This module cannot evaluate VPSC and is not imported by design or sampling.
"""
import csv
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_triangular, subspace_angles

from bcc_case import HERE, config
from run_bcc import load_problem
from production_common import save_json
from vpsc_opt.cases import parameter_space
from vpsc_opt.diagnostics import conditional_information
from vpsc_opt.likelihood import GaussianObservation
from vpsc_opt.space import finite_difference


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def angle_degrees(a, b):
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    if denominator == 0:
        return None
    return float(np.degrees(np.arccos(np.clip(a@b/denominator, -1., 1.))))


def compare():
    started = time.process_time()
    case = config()['case']; space = parameter_space(case)
    sources = [HERE/'conditional_sensitivities.npz', HERE/'conditional_sensitivity.json',
               HERE/'posterior_representatives_20261116.npz', HERE/'bcc_case.py']
    native = np.load(sources[0])
    native_records = json.loads(sources[1].read_text())['records']
    representatives = np.load(sources[2])
    states = {'generating_posthoc': space.unit(case['truth'])}
    states.update({name: representatives[name] for name in representatives.files})
    columns = []; groups = []; matrices = {}; records = []
    for seed in [20261116, 20261117]:
        directory = HERE/f'designs_{seed}'/'seed17_conditional'
        observation_file = HERE/f'observation_{seed}'/'observations.npz'
        observation_manifest = HERE/f'observation_{seed}'/'observation_manifest.json'
        observed = np.load(observation_file)
        manifest = json.loads(observation_manifest.read_text())
        target = SimpleNamespace(tasks=[t for t in case['tasks'] if t['role']=='calibration'],
            obs=GaussianObservation(observed['values'], observed['covariance']),
            slices={path: slice(*pair) for path, pair in manifest['slices'].items()})
        problem = load_problem(target, directory)
        L = np.linalg.cholesky(observed['covariance'])
        sources += [observation_file, observation_manifest]
        sources += [directory/f'query_24_{t["name"]}_gp.npz' for t in target.tasks]
        for native_record in native_records:
            state = native_record['state']; step = native_record['step']; z = states[state]
            Jn = native[f'{state}__step{step}']
            def response(v):
                return problem.weights@problem.predictions(v)[0]
            Jg = solve_triangular(L, finite_difference(response, z, step=step, valid=space.valid), lower=True)
            delta = Jg-Jn
            key = f'{seed}__{state}__step{step}'
            matrices[key+'__native_whitened'] = Jn
            matrices[key+'__GP_whitened'] = Jg
            matrices[key+'__unit_state'] = z
            entry = {'noise_seed': seed, 'design_seed': 17, 'strategy': 'conditional',
                'state': state, 'FD_step_unit': step,
                'whitened_J_Frobenius_error': float(np.linalg.norm(delta)),
                'whitened_J_Frobenius_relative_error': float(np.linalg.norm(delta)/np.linalg.norm(Jn)),
                'native_singular_values': np.linalg.svd(Jn, compute_uv=False),
                'GP_singular_values': np.linalg.svd(Jg, compute_uv=False)}
            records.append(entry)
            for j, name in enumerate(case['parameter_names']):
                columns.append({k: entry[k] for k in ['noise_seed', 'design_seed', 'strategy', 'state', 'FD_step_unit',
                    'whitened_J_Frobenius_error', 'whitened_J_Frobenius_relative_error']} | {
                    'parameter': name, 'native_column_norm': float(np.linalg.norm(Jn[:, j])),
                    'GP_column_norm': float(np.linalg.norm(Jg[:, j])),
                    'column_absolute_error': float(np.linalg.norm(delta[:, j])),
                    'column_relative_error': float(np.linalg.norm(delta[:, j])/np.linalg.norm(Jn[:, j])),
                    'column_angle_degrees': angle_degrees(Jn[:, j], Jg[:, j])})
            for name, group in case['groups'].items():
                In = conditional_information(Jn, group); Ig = conditional_information(Jg, group)
                en, Un = np.linalg.eigh(In); eg, Ug = np.linalg.eigh(Ig)
                # Verifies the saved matrices' whitening interpretation, not only shape.
                assert np.allclose(en, native_record['conditional_eigenvalues'][name], rtol=1e-10, atol=1e-12)
                kn = int(np.sum(en <= max(1., en[0])+1e-8*max(1., en[-1])))
                kg = int(np.sum(eg <= max(1., eg[0])+1e-8*max(1., eg[-1])))
                principal = np.degrees(subspace_angles(Un[:, :kn], Ug[:, :kn]))
                matrices[key+'__'+name+'__native_information'] = In
                matrices[key+'__'+name+'__GP_information'] = Ig
                for k in range(len(group)):
                    groups.append({'noise_seed': seed, 'design_seed': 17, 'strategy': 'conditional', 'state': state,
                        'FD_step_unit': step, 'group': name, 'ascending_eigenvalue_index': k,
                        'native_eigenvalue': float(en[k]), 'GP_eigenvalue': float(eg[k]),
                        'absolute_eigenvalue_error': float(abs(eg[k]-en[k])),
                        'matched_eigenvector_acute_angle_degrees': float(np.degrees(np.arccos(np.clip(abs(Un[:, k]@Ug[:, k]), 0., 1.)))),
                        'native_weak_dimension': kn, 'GP_weak_dimension_by_same_rule': kg,
                        'native_dimension_matched_weak_subspace_max_angle_degrees': float(max(principal)),
                        'information_Frobenius_relative_error': float(np.linalg.norm(Ig-In)/max(np.linalg.norm(In), 1e-300))})
    outputs = [HERE/'GP_native_Jacobian_columns.csv', HERE/'GP_native_conditional_information.csv',
               HERE/'GP_native_Jacobian_comparison.npz']
    write_csv(outputs[0], columns); write_csv(outputs[1], groups)
    np.savez_compressed(outputs[2], **matrices)
    save_json(HERE/'GP_native_Jacobian_comparison.json', {
        'native_calls': 0, 'python_CPU_seconds': time.process_time()-started, 'records': records,
        'source_sha256': {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        'export_sha256': {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in outputs},
        'scope': 'Posthoc diagnostic at generating and already-used native-posterior representative states; no learning/proposal/sampler dependency.',
        'coordinates': 'Affine unit-prior coordinates, matching clipped central/one-sided FD endpoints at steps0.01,0.02,0.04.',
        'whitening': 'Native NPZ stores L^-1 dresponse/dz already; GP Jacobians are multiplied by the identical saved-observation covariance L^-1. Both responses use stress/tau_ref=20MPa.',
        'conditional_information': '(I-S_other pinv(S_other)) S_group, residual Gram matrix, same rtol1e-8 as acquisition.',
        'angles': 'Acute sorted-eigenvector angles are basis-sensitive near eigenvalue clusters. Weak-subspace angles compare the native lowest-k subspace to the GP lowest-k subspace using native k; separate GP-rule k is reported. Full-group spaces have angle0 trivially.',
        'limitation': 'Native stresses have finite printed precision and conditional spectra are step-sensitive. Agreement of dominant response derivatives does not establish accurate weak conditional information or six-parameter identifiability.'})
    print('Posthoc GP/native Jacobian export complete; native calls0.', flush=True)


if __name__ == '__main__':
    compare()
