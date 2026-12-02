"""Direct curve calibration using the same native tasks, priors and observations."""
from pathlib import Path
import time
import numpy as np
from scipy.linalg import solve_triangular
from .baselines import optimise
from .cases import parameter_space
from .likelihood import mixture_loglike
from .solver import write_json


def run_point(config,root,runner,observation,slices,blocks,forward_records,started_wall,started_cpu,event_start,progress=None,curve_data=None):
    root=Path(root);case=config['case'];space=parameter_space(case)
    tasks=[t for t in case['tasks'] if t['role']=='calibration'];paths=list(slices)
    lookup={(t['texture_id'],t['path']):t for t in tasks};weights=case['texture_weights']
    method=config['calibration_method']
    if method=='least_squares' and len(weights)!=1:raise ValueError('Least squares requires a fixed texture; use DE/GP-EI for mixture NLL')
    L=np.linalg.cholesky(observation.covariance)
    def predictions(z):
        return np.array([np.concatenate([runner.evaluate(space.physical(z),lookup[(k,p)])['vector'] for p in paths]) for k in range(len(weights))])
    def residual(z):
        pred=predictions(z)
        if len(weights)==1:return solve_triangular(L,observation.values-pred[0],lower=True)
        value,_=mixture_loglike(observation,pred,weights)
        return np.array([np.sqrt(max(0.,2*(observation.normalisation-value)))])
    external=config.get('data_mode')=='curves'
    initial=space.unit(case['truth']) if external else None
    result=optimise(space,residual,method,config.get('point_budget',100),config.get('seed',20261115),initial)
    z=np.array(result['best_unit']);_,rho=mixture_loglike(observation,predictions(z),weights)
    for path in paths:
        component_results=[runner.evaluate(space.physical(z),lookup[(k,path)]) for k in range(len(weights))]
        value=sum(rho[k]*r['vector'] for k,r in enumerate(component_results))
        np.savez_compressed(root/(path+'_calibration_fit.npz'),strain=blocks[path]['strain'],observed=observation.values[slices[path]],best_visited=value,unit_state=z)
        for k,r in enumerate(component_results):
            if 'run_dir' in r:forward_records.append({'task':lookup[(k,path)],'run_dir':r['run_dir'],'kind':'point-calibration'})
    prediction={}
    synthetic_reference={}
    for task in case['tasks']:
        if task['role']=='prediction':
            response=runner.evaluate(space.physical(z),task)
            reference=(curve_data or {}).get(task['path']);ref=np.array([]) if reference is None else reference.values/case['tau_ref_MPa']
            if not external:
                if task['path'] not in synthetic_reference:
                    generating=next(t for t in case['tasks'] if t['path']==task['path'] and t['texture_id']==config.get('generating_texture',0))
                    generated=runner.evaluate(case['truth'],generating);synthetic_reference[task['path']]=generated['vector']
                    if 'run_dir' in generated:forward_records.append({'task':generating,'run_dir':generated['run_dir'],'kind':'synthetic-heldout-generating'})
                ref=synthetic_reference[task['path']]
            reference_kind='none' if len(ref)==0 else ('observed_curve' if external else 'synthetic_latent')
            np.savez_compressed(root/(task['name']+'_point_prediction.npz'),strain=response['strain'],response=response['vector'],reference=ref,reference_kind=reference_kind)
            if 'run_dir' in response:forward_records.append({'task':task,'run_dir':response['run_dir'],'kind':'point-prediction'})
            prediction[task['name']]={'reference_available':len(ref)>0,'reference_kind':reference_kind,
                'relative_rmse':None if len(ref)==0 else float(np.linalg.norm(response['vector']-ref)/max(np.linalg.norm(ref),1e-12)),
                'interpretation':'given fitted parameters; no posterior interval'}
    events=runner.events[event_start:]
    summary={'schema':1,'result_kind':'point_estimate','calibration_method':method,'material':case['material'],
             'parameter_names':case['parameter_names'],'parameter_count':space.d,'parameter_settings':case.get('parameter_settings',[]),
             'data_mode':'curves' if external else 'synthetic','truth':None if external else case['truth'],
             'best_parameters':result['best_physical'],'objective':result['best_objective'],'objective_calls':result['objective_calls'],
             'training_tasks':[t['name'] for t in tasks],'prediction':prediction,'executable_sha256':getattr(runner,'executable_hash','analytic-test-function'),
             'cost':{'core_seconds':time.process_time()-started_cpu+sum(e.get('charged_cpu_seconds',e['cpu_seconds']) for e in events),
                     'actual_core_seconds':time.process_time()-started_cpu+sum(e.get('cost_seconds',e['cpu_seconds']) for e in events),
                     'wall_seconds':time.perf_counter()-started_wall,'original_solver_evaluations':sum(not e['cached'] for e in events),
                     'failed_evaluations':sum(e.get('failed',False) for e in events)},
             'interpretation':'Point estimate conditional on fixed parameters and curve conventions. No posterior or uncertainty interval was computed.'}
    from .platform import timing_summary
    summary['cost'].update(timing_summary(events))
    write_json(root/'optimisation_history.json',result)
    write_json(root/'forward_records.json',forward_records);write_json(root/'solver_events.json',events);write_json(root/'summary.json',summary)
    if progress:progress(f'Point calibration completed: {result["objective_calls"]} objective evaluations; objective={result["best_objective"]:.6g}')
    return summary
