"""Independent original-solver sensitivity checks against frozen response GPs."""
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import solve_triangular
from .cases import parameter_space
from .diagnostics import conditional_information
from .gp import BlockGP
from .solver import VPSCRunner, write_json,digest_file
from .space import finite_difference
from .platform import timing_summary


def compare_sensitivities(original, surrogate, z, covariance, groups, valid=None, step=1e-3):
    L = np.linalg.cholesky(covariance)
    exact = finite_difference(original,z,step,valid)
    approx = finite_difference(surrogate,z,step,valid)
    s = solve_triangular(L,exact,lower=True); shat = solve_triangular(L,approx,lower=True)
    return {'unit_state':np.asarray(z).tolist(),'step_in_unit_coordinates':step,
            'original_jacobian':exact.tolist(),'surrogate_jacobian':approx.tolist(),
            'relative_whitened_jacobian_error':float(np.linalg.norm(s-shat)/max(np.linalg.norm(s),1e-12)),
            'original_group_eigenvalues':{g:np.linalg.eigvalsh(conditional_information(s,ids)).tolist() for g,ids in groups.items() if ids},
            'surrogate_group_eigenvalues':{g:np.linalg.eigvalsh(conditional_information(shat,ids)).tolist() for g,ids in groups.items() if ids}}


def audit_campaign(directory, states=2, step=1e-3):
    root = Path(directory).resolve(); config = json.loads((root/'config.json').read_text(encoding='utf-8')); case = config['case']
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'));sources=json.loads((root/'source_manifest.json').read_text(encoding='utf-8'))
    if digest_file(config['executable'])!=summary['executable_sha256']:
        raise ValueError('Executable provenance changed; run a new campaign before sensitivity auditing')
    for name in ('cases.py','solver.py','platform.py','space.py','parameters.py','gp.py','likelihood.py','curves.py','external.py'):
        if name in sources and digest_file(Path(__file__).with_name(name))!=sources[name]:
            raise ValueError(f'Source provenance changed ({name}); do not interpret cross-version differences as emulator error')
    space = parameter_space(case); observed = np.load(root/'observations.npz')
    if summary.get('result_kind')=='point_estimate':
        runner=VPSCRunner(config['executable'],case,config.get('cache_directory',root/'runs'),config.get('solver_timeout',180))
        tasks=[t for t in case['tasks'] if t['role']=='calibration'];z=space.unit(summary['best_parameters'])
        records=[];start=time.perf_counter();cpu=time.process_time();L=np.linalg.cholesky(observed['covariance'])
        for k in range(len(case['texture_weights'])):
            component=[t for t in tasks if t['texture_id']==k]
            original=lambda q:np.concatenate([runner.evaluate(space.physical(q),t)['vector'] for t in component])
            jac=finite_difference(original,z,step,space.valid);fine=finite_difference(original,z,step/2,space.valid)
            s=solve_triangular(L,jac,lower=True)
            records.append({'texture_component':k,'unit_state':z.tolist(),'step_in_unit_coordinates':step,'original_jacobian':jac.tolist(),
                            'original_step_refinement_relative_change':float(np.linalg.norm(jac-fine)/max(np.linalg.norm(fine),1e-12)),
                            'original_group_eigenvalues':{g:np.linalg.eigvalsh(conditional_information(s,ids)).tolist() for g,ids in case['groups'].items() if ids}})
        result={'kind':'original-solver sensitivity at fitted point','records':records,'wall_seconds':time.perf_counter()-start,
                'core_seconds':time.process_time()-cpu+sum(e.get('charged_cpu_seconds',e['cpu_seconds']) for e in runner.events),
                'events':runner.events,'cost':timing_summary(runner.events),
                'interpretation':'Local finite differences and step refinement only; no surrogate comparison or global identifiability claim.'}
        write_json(root/'sensitivity_audit.json',result);return result
    posterior = np.load(root/'posterior.npz')['unit_chains'].reshape(-1,space.d)
    runner = VPSCRunner(config['executable'],case,config.get('cache_directory',root/'runs'),config.get('solver_timeout',180))
    tasks = [t for t in case['tasks'] if t['role']=='calibration']
    models = {}
    for task in tasks:
        data=np.load(root/(task['name']+'_frozen_gp.npz'))
        models[task['name']]=BlockGP(length_scale=data['length_scale']).fit(data['x'],data['y'],output_cov=data['output_covariance'],optimise=False)
    records=[]; start=time.perf_counter(); cpu=time.process_time()
    for index in np.linspace(0,len(posterior)-1,min(states,len(posterior)),dtype=int):
        z=posterior[index]
        for k in range(len(case['texture_weights'])):
            component=[t for t in tasks if t['texture_id']==k]
            original=lambda q:np.concatenate([runner.evaluate(space.physical(q),t)['vector'] for t in component])
            surrogate=lambda q:np.concatenate([models[t['name']].predict(q)[0] for t in component])
            record=compare_sensitivities(original,surrogate,z,observed['covariance'],case['groups'],space.valid,step)
            record['texture_component']=k
            # A second perturbation scale detects PTR jumps and finite-output precision sensitivity.
            finer=compare_sensitivities(original,surrogate,z,observed['covariance'],case['groups'],space.valid,step/2)
            a=np.array(record['original_jacobian']);b=np.array(finer['original_jacobian'])
            record['original_step_refinement_relative_change']=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
            records.append(record)
    result={'records':records,'wall_seconds':time.perf_counter()-start,
            'core_seconds':time.process_time()-cpu+sum(e.get('charged_cpu_seconds',e['cpu_seconds']) for e in runner.events),
            'events':runner.events,'cost':timing_summary(runner.events),
            'interpretation':'Selected-state finite differences only. Step sensitivity can reflect PTR nonsmoothness; no whole-domain identifiability claim.'}
    write_json(root/'sensitivity_audit.json',result)
    return result
