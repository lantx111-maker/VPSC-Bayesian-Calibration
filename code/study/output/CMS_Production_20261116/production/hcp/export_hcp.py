"""Machine-readable figure sources from qualified HCP native study records.

CSV files are scientific plot intermediates requested for DataGraph/Python,
with actual calculations retained in the owning NumPy/JSON source records.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import copy
import csv
import json
import os
import sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from hcp_inference import load_target
from production_hcp import load_reference
from production_common import (save_json,posterior_metrics,weighted_summary)
from vpsc_opt.campaign import ActiveProblem
from vpsc_opt.gp import BlockGP
import numpy as np


def csv_file(path,records):
    if not records:return
    fields=list(dict.fromkeys(k for row in records for k in row))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader();writer.writerows(records)


def checkpoint_problem(target,path,strategy,epoch):
    gps={}
    for task in target.tasks:
        a=np.load(path/f'query_{epoch:02d}_{task["name"]}_gp.npz')
        gps[task['name']]=BlockGP(length_scale=a['length_scale'],nugget=float(a['nugget'])).fit(
            a['x'],a['y'],output_cov=a['output_covariance'],optimise=False)
    case=copy.deepcopy(target.case)
    if strategy=='joint':case['groups']={'joint':list(range(target.space.d))}
    return ActiveProblem(case,target.obs,gps,target.slices)


def learning(noises=None,strategies=None,design_seeds=None,output=None,reuse_metrics=True):
    records=[]
    for noise in (noises or [20261116,20261117]):
        where=HERE/'full'/str(noise);refpath=where/'reference/frozen/reference_summary.json'
        if not refpath.exists() or json.loads(refpath.read_text())['status']!='complete':continue
        target=load_target(noise);reference=load_reference(refpath.parent)
        native_vectors=np.load(refpath.parent/'native_calibration_vectors.npz')['full_native_vectors']
        stress_indices=np.concatenate([np.arange(s.start,s.start+21) for s in target.slices.values()])
        texture_indices=np.concatenate([np.arange(s.start+21,s.start+30) for s in target.slices.values()])
        PTR_indices=np.concatenate([np.arange(s.start+30,s.stop) for s in target.slices.values()])
        for strategy in (strategies or ['conditional','density','joint','space_filling']):
            for seed in (design_seeds or [17,29,43,61,89]):
                path=where/'training'/f'{strategy}_{seed}'
                if not (path/'pilot_checkpoint.json').exists() or not (path/'training_summary.json').exists():continue
                pilot=json.loads((path/'pilot_checkpoint.json').read_text())
                queries=json.loads((path/'acquisition.json').read_text()) if (path/'acquisition.json').exists() else []
                for epoch in range(len(queries)+1):
                    if not (path/f'query_{epoch:02d}_{target.tasks[0]["name"]}_gp.npz').exists():continue
                    problem=checkpoint_problem(target,path,strategy,epoch)
                    # Native integration and GP arrays are immutable. Resume
                    # all-N metrics exactly from their saved JSON when source
                    # reference ESS/logZ match, rather than recomputing every
                    # large forward for a reporting-only normalizer change.
                    reference_z=reference['z'];original_predictions=problem.predictions;response_cache={}
                    def cached_predictions(z):
                        if z is reference_z:
                            if 'response' not in response_cache:response_cache['response']=original_predictions(z)
                            return response_cache['response']
                        return original_predictions(z)
                    problem.predictions=cached_predictions
                    metric_path=path/f'query_{epoch:02d}_reference_metrics.json';m=None
                    if reuse_metrics and metric_path.exists():
                        try:candidate=json.loads(metric_path.read_text())
                        except json.JSONDecodeError:candidate={}
                        if candidate.get('reference_IS_ess')==reference['summary']['ess'] and abs(candidate.get('logZ_native',np.inf)-reference['summary']['logZ'])<1e-10 and 'calibration_response_error_under_native_posterior' in candidate:
                            m=candidate
                    if m is None:
                        m=posterior_metrics(problem,reference);predicted=cached_predictions(reference_z)[:,0,:]
                        differences=np.zeros_like(predicted);valid_native=np.isfinite(reference['logp'])
                        differences[valid_native]=predicted[valid_native]-native_vectors[valid_native]
                        response_errors={}
                        for label,indices,scale in [('stress_MPa',stress_indices,20.),('texture',texture_indices,1.),('PTR',PTR_indices,1.)]:
                            squared=np.mean((differences[:,indices]*scale)**2,axis=1)
                            response_errors['native_posterior_response_RMSE_'+label]=float(np.sqrt(reference['weights']@squared))
                        m['calibration_response_error_under_native_posterior']=response_errors
                        m['calibration_response_error_measure']='native original-likelihood posterior; GP mean vs paired original complete history, not a held-out emulator'
                        save_json(metric_path,m)
                    else:response_errors=m['calibration_response_error_under_native_posterior']
                    timing=pilot if epoch==0 else queries[epoch-1]
                    cost=timing['cost'] if epoch==0 else timing['cost_snapshot']
                    reliable=m['KL_reliable'];independent=None
                    gpdir=path/f'query_{epoch:02d}_GP_reference'
                    if (gpdir/'gp_reference_summary.json').exists() and json.loads((gpdir/'gp_reference_summary.json').read_text())['status']=='complete':
                        from hcp_gp_reference import independent_gp_metrics
                        gps=json.loads((gpdir/'gp_reference_summary.json').read_text());saved=path/f'query_{epoch:02d}_independent_GP_metrics.json'
                        if reuse_metrics and saved.exists():
                            previous=json.loads(saved.read_text())
                            if previous.get('GP_IS_ESS')==gps['ESS'] and previous.get('native_IS_ESS')==reference['summary']['ess']:independent=previous
                        if independent is None:
                            gpa=np.load(gpdir/'gp_reference_population.npz')
                            independent=independent_gp_metrics(problem,reference,{k:gpa[k] for k in ['z','logp','logq','weights']}|{'summary':gps})
                            save_json(saved,independent)
                    forward_reliable=reliable or independent is not None and independent['forward_KL_reliable']
                    reverse_validation=None
                    reverse_file=path/f'query_{epoch:02d}_reverse_KL_two_stage_uncertainty.json'
                    if reverse_file.exists():
                        candidate=json.loads(reverse_file.read_text())
                        if candidate['KL_reverse_reliable']:reverse_validation=candidate
                    representative=strategy=='conditional' and seed==17 and epoch==48
                    reverse_reliable=representative and (reliable or reverse_validation is not None)
                    moment_reliable=reliable or independent is not None and independent['global_GP_moments_reliable']
                    moments=m if reliable or independent is None else independent
                    records.append({'material':'HCP12','observation_seed':noise,'design_seed':seed,'strategy':strategy,
                        'additional_histories':epoch,'pilot_histories':208,'KL_both_reliable':bool(forward_reliable and reverse_reliable),
                        'KL_forward_reliable':forward_reliable,'global_GP_moments_reliable':moment_reliable,
                        'KL_native_to_GPmean':m['KL_native_to_GPmean'] if reliable else independent['forward_KL_native_to_GPmean'] if forward_reliable else '',
                        'KL_GPmean_to_native':reverse_validation['reverse_KL'] if representative and reverse_validation is not None else m['KL_GPmean_to_native'] if representative and reliable else '',
                        'KL_native_to_GPmean_MCSE':m['KL_native_to_GPmean_MCSE_delta'] if reliable else independent['forward_KL_MCSE_delta'] if forward_reliable else '',
                        'KL_GPmean_to_native_MCSE':reverse_validation['total_MCSE_delta'] if representative and reverse_validation is not None else m['KL_GPmean_to_native_MCSE_delta'] if representative and reliable else '',
                        'reference_IS_ESS':m['reference_IS_ess'],'surrogate_IS_ESS':m['surrogate_IS_ess'],
                        'native_centered_log_error_risk':m['native_posterior_centered_log_error_risk'],
                        'native_centered_log_error_risk_MCSE':m['native_posterior_centered_log_error_risk_MCSE_delta'],
                        'native_centered_log_error_risk_reliable':m['native_posterior_centered_log_error_risk_reliable'],
                        **response_errors,
                        'max_mean_bias_posterior_SD':moments['max_abs_mean_standardised'] if moment_reliable else '',
                        'rms_mean_bias_posterior_SD':float(np.sqrt(np.mean(np.array(moments['mean_standardised'])**2))) if moment_reliable else '',
                        'covariance_standardised_Frobenius':moments['covariance_standardised_frobenius'] if moment_reliable else '',
                        'max_quantile_bias_posterior_SD':moments['quantile_standardised_max'] if moment_reliable else '',
                        'native_cold_CPU_seconds':cost['native_cost_seconds_cold'] if cost['cpu_time_measured'] else '',
                        'native_actual_CPU_seconds':cost['native_cost_seconds_actual'] if cost['cpu_time_measured'] else '',
                        'native_cold_budget_seconds':cost['native_cost_seconds_cold'],
                        'native_CPU_time_measured':cost['cpu_time_measured'],
                        'Python_CPU_seconds':timing.get('python_cpu_seconds',timing.get('cumulative_python_cpu_seconds','')),
                        'wall_seconds':timing.get('wall_seconds',timing.get('cumulative_wall_seconds','')),
                        'frozen_GP_source':str(path/f'query_{epoch:02d}_*gp.npz'),
                        'metrics_source':str(path/f'query_{epoch:02d}_reference_metrics.json')})
                    problem.predictions=original_predictions
    output=Path(output) if output else HERE/'learning_metrics.csv'
    csv_file(output,records)
    save_json(output.with_name(output.stem+'_definition.json'),{'rows':len(records),'KL_policy':'Both KL values exported only when native and GP weighted ESS and independent normaliser stability pass',
        'validation_cost':'Retrospective metric CPU/wall excluded from inference training cost; see per-method records',
        'mean_and_quantile_policy':'Finite-population diagnostics retained with native/GP ESS so uncertainty can be assessed',
        'reference_cost':'Separately stored in each accepted reference directory; not charged as inference acceleration'})
    print('exported learning rows',len(records),flush=True)


def posterior(noise,stress_only=False,prediction_draws=256,workers=4):
    where=HERE/('stress_only' if stress_only else 'full')/str(noise)
    target=load_target(noise,stress_only);ref=load_reference(where/'reference/frozen');z=ref['z'];w=ref['weights']
    physical=target.space.physical(z)*target.case['tau_ref_MPa'];s=weighted_summary(physical,w)
    truth=np.asarray(target.case['truth'])*target.case['tau_ref_MPa'];parameter_rows=[]
    for j,name in enumerate(target.space.names):
        parameter_rows.append({'material':'HCP12','observation_seed':noise,'observation_set':'stress' if stress_only else 'stress_texture_PTR',
            'parameter':name,'unit':'MPa','mean':s['mean'][j],'SD':float(np.sqrt(s['covariance'][j,j])),
            'q025':s['quantiles'][0,j],'median':s['quantiles'][1,j],'q975':s['quantiles'][2,j],
            'prescribed_input':truth[j],'input_within95':bool(s['quantiles'][0,j]<=truth[j]<=s['quantiles'][2,j]),
            'reference_IS_ESS':ref['summary']['ess'],'source':str(where/'reference/frozen/reference_population.npz')})
    csv_file(where/'posterior_parameters.csv',parameter_rows)
    rng=np.random.default_rng(noise+29731);ids=rng.choice(len(z),prediction_draws,replace=True,p=w)
    unique_states,inverse=np.unique(z[ids],axis=0,return_inverse=True)
    task=next(t for t in target.case['tasks'] if t['role']=='prediction')
    # The full native vector is required even for stress-only calibration.
    base=target.base if stress_only else target;base.phase='heldout_original_prediction'
    with ThreadPoolExecutor(max_workers=workers) as pool:
        response=list(pool.map(lambda state:base.evaluate(base.space.physical(state),task)['vector'],unique_states))
    draws=np.asarray(response)[inverse];m=target.case['stress_samples'];scale=np.r_[np.full(m,20.),np.ones(draws.shape[1]-m)]
    displayed=draws*scale;quant=np.quantile(displayed,[.025,.5,.975],axis=0)
    path=where/'heldout_latent_predictive.npz'
    np.savez_compressed(path,unit_states=z[ids],reference_indices=ids,unique_unit_states=unique_states,
        full_native_draws=draws,display_scale=scale,mean=displayed.mean(axis=0),SD=displayed.std(axis=0),quantiles=quant)
    rows=[];stressgrid=np.linspace(target.case['strain_min'],target.case['strain_end'],m)
    for j in range(draws.shape[1]):
        if j<m:observable='von_Mises_Cauchy_stress';strain=stressgrid[j];unit='MPa'
        elif j<m+9:observable=['P2_cz','P4_cz','cx2_minus_cy2'][(j-m)%3];strain=target.case['texture_strains'][(j-m)//3];unit='1'
        else:observable='PTR_EFFR4';strain=target.case['texture_strains'][j-m-9];unit='1'
        rows.append({'material':'HCP12','observation_seed':noise,'calibration_observations':'stress' if stress_only else 'stress_texture_PTR',
            'path':'compression_z','observable':observable,'strain':strain,'unit':unit,'mean':float(displayed[:,j].mean()),
            'SD':float(displayed[:,j].std()),'mean_conditional_resampling_MCSE':float(displayed[:,j].std(ddof=1)/np.sqrt(prediction_draws)),'q025':quant[0,j],'median':quant[1,j],'q975':quant[2,j],
            'scope':'pointwise latent native prediction; observation noise not added','posterior_draws':prediction_draws,
            'reference_IS_ESS':ref['summary']['ess'],'source':str(path)})
    csv_file(where/'heldout_latent_predictive.csv',rows)
    phase=1
    while (where/f'heldout_prediction_phase_{phase:02d}_events.json.gz').exists():phase+=1
    base.save_events(where/f'heldout_prediction_phase_{phase:02d}_events.json.gz')
    save_json(where/f'heldout_prediction_phase_{phase:02d}_cost.json',base.cost_snapshot())
    print('exported posterior/prediction',noise,stress_only,len(unique_states),'unique histories',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['learning','posterior']);p.add_argument('--observation-seed',type=int,default=20261116)
    p.add_argument('--stress-only',action='store_true');p.add_argument('--prediction-draws',type=int,default=256);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--wait-for',type=Path)
    a=p.parse_args()
    if a.wait_for:
        import time
        while not a.wait_for.exists():time.sleep(.5)
    learning() if a.phase=='learning' else posterior(a.observation_seed,a.stress_only,a.prediction_draws,a.workers)
