"""Source-backed posthoc BCC production diagnostics and prediction quadrature."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import norm

from bcc_case import HERE,ROOT,EXE,config
from run_bcc import target_for,load_reference,load_problem,qualified_metrics
from production_common import save_json,weighted_summary,importance_weights
from vpsc_opt.likelihood import GaussianObservation
from vpsc_opt.cases import kinematic_strain
from vpsc_opt.diagnostics import _ess,conditional_information,weak_summary


def write_csv(path,rows):
    import csv
    if not rows:return
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def deployment_history_ledger(noise_seed,mode):
    """Cold-scenario memoisation: union required histories across ALL stages."""
    directory=HERE/f'{mode}_{noise_seed}';paths=[];requests=[];explicit_attempts=[]
    final_gp=(directory/'final_sampling_dependencies.json').exists()
    if mode=='da' or final_gp:paths.append(HERE/f'designs_{noise_seed}'/'seed17_conditional'/'native_requests.json.gz')
    paths += ([directory/'native_requests.json.gz'] if final_gp else [directory/'own_startup_adaptation'/'native_requests.json.gz',directory/'native_requests.json.gz'])
    discarded=directory/'discarded_sampling_warmup_cost.json'
    if discarded.exists():
        old=Path(json.loads(discarded.read_text())['old_attempt_path']);paths.append(old/'native_requests.json.gz')
        with gzip.open(old/'partial_warmup_attempt_receipts.json.gz','rt') as stream:explicit_attempts=json.load(stream)
        paths.append(old/'partial_warmup_attempt_receipts.json.gz')
    for path in paths:
        if path.name=='partial_warmup_attempt_receipts.json.gz' or not path.exists():continue
        with gzip.open(path,'rt') as stream:
            requests.extend(r for r in json.load(stream) if r.get('phase')!='observation_generation')
    keys={r['cache_key'] for r in requests}|{r['cache_key'] for r in explicit_attempts}
    successful=[];linked_failures=set();new_actual_runs=set();requested_runs={}
    for request in requests:
        if request.get('success') and request.get('run_dir'):requested_runs.setdefault(request['cache_key'],[]).append(request['run_dir'])
        if request.get('success') and not request.get('cache_existed_at_request',True) and request.get('run_dir'):new_actual_runs.add(request['run_dir'])
    for key in sorted(keys):
        candidates=[Path(run)/'receipt.json' for run in requested_runs.get(key,[])]
        index=next((p for p in candidates if p.exists()),HERE/'native_cache'/(key+'.json'))
        if index.exists():
            receipt=json.loads(index.read_text());successful.append(receipt)
            linked_failures.update(receipt.get('previous_attempt_receipts',[]))
    additional_failed=[r for r in explicit_attempts if not r['success'] and str(Path(r['run_dir'])/'receipt.json') not in linked_failures]
    cold=sum(r['creation_cost_seconds'] for r in successful)+sum(r['cost_seconds'] for r in additional_failed)
    actual_known={r['run_dir']:r for r in successful if r['run_dir'] in new_actual_runs}
    # Every explicit partial attempt was actual new native work, established by
    # the sole-writer receipt ledger archived at interruption.
    for r in explicit_attempts:
        if r['success']:actual_known[r['run_dir']]=r
    actual=sum(r.get('creation_cost_seconds',r['cost_seconds']) for r in actual_known.values())+sum(r['cost_seconds'] for r in additional_failed)
    result={'unique_required_successful_histories':len(successful),'unique_attempted_cache_keys':len(keys),
        'explicit_additional_failed_attempts':len(additional_failed),'logical_cold_native_CPU_seconds_unique_history_union':cold,
        'native_CPU_seconds_actual_new_in_deployment_requests':actual,'trace_paths':[str(p) for p in paths if p.exists()],
        'cache_keys':sorted(keys),'failed_attempt_receipts':[str(Path(r['run_dir'])/'receipt.json') for r in additional_failed],
        'policy':'Union cache keys across own startup, tuning, AL training if used, discarded warmup and retained sampling; each successful history creation/retry cost once, each unlinked failed attempt once. No validation-reference cost charged.'}
    save_json(directory/'deployment_unique_history_ledger.json',result)
    return result


def final_gp_sampling_row(noise_seed,mode,r,ref):
    directory=HERE/f'{mode}_{noise_seed}';dependencies=json.loads((directory/'final_sampling_dependencies.json').read_text())
    training=json.loads((HERE/f'designs_{noise_seed}'/'seed17_conditional'/'training_summary.json').read_text())
    ledger=deployment_history_ledger(noise_seed,mode);a=np.load(directory/'chains.npz');chain=a['unit_chains'][:,int(a['burn']):];flat=chain.reshape(-1,6)
    s=weighted_summary(flat,np.ones(len(flat))/len(flat));native=weighted_summary(ref['z'],ref['weights']);sd=np.sqrt(np.diag(native['covariance']));d=r['diagnostics']
    native_cpu=ledger['logical_cold_native_CPU_seconds_unique_history_union'];python=r['python_cpu_seconds']+training['python_cpu_seconds']+dependencies['GP_proposal_build_python_cpu_seconds']
    raw_ess=np.asarray([_ess(chain[:,:,j]) for j in range(6)]);chain_se=np.sqrt(np.diag(s['covariance'])/np.maximum(raw_ess,1.))
    nref=len(ref['z']);ref_se=np.sqrt(nref/(nref-1)*np.sum(ref['weights'][:,None]**2*(ref['z']-native['mean'])**2,axis=0))
    discrepancy=(s['mean']-native['mean'])/sd;discrepancy_se=np.sqrt(chain_se**2+ref_se**2)/sd
    return {'observation_seed':noise_seed,'method':mode,'converged':d['converged'],
        'coordinate_and_mechanism_rhat_max':d['rhat_max'],'coordinate_and_mechanism_ESS_min':d['ess_min'],'all_diagnostics':d['diagnostics'],
        'steps_per_chain':r['steps_per_chain'],'acceptance':r['acceptance'],'stage1_acceptance':r['stage1_acceptance'],
        'proposal_kind':'GP_only_shared_by_both_methods','native_calls_sampling':r['cost']['native_histories'],'exact_target_attempts':r['exact_calls'],
        'native_CPU_sampling':r['cost']['native_cost_seconds_actual'],'native_CPU_own_startup':0.,
        'native_CPU_AL_training_if_used':training['cost']['native_cost_seconds_cold'],'native_CPU_deployment_total':native_cpu,
        'native_CPU_deployment_total_deduplicated':native_cpu,'unique_required_successful_histories':ledger['unique_required_successful_histories'],
        'stage_trace_paths':ledger['trace_paths'],'GP_training_and_acquisition_python_CPU':training['python_cpu_seconds'],
        'GP_proposal_build_and_sealing_python_CPU':dependencies['GP_proposal_build_python_cpu_seconds'],
        'sampling_python_CPU_seconds':r['python_cpu_seconds'],'CPU_deployment_total':native_cpu+python,
        'native_CPU_per_minimum_ESS_deployment_total':native_cpu/d['ess_min'],'CPU_per_minimum_ESS_deployment_total':(native_cpu+python)/d['ess_min'],
        'sampling_wall_seconds':r['wall_seconds'],'GP_proposal_build_and_sealing_wall_seconds':dependencies['GP_proposal_build_wall_seconds'],
        'AL_training_observed_wall_seconds':training['wall_seconds'],
        'max_abs_mean_standardised':float(np.max(abs(s['mean']-native['mean'])/sd)),
        'mean_discrepancy_standardised':discrepancy,'mean_discrepancy_standardised_MCSE':discrepancy_se,
        'mean_discrepancy_divided_by_combined_MCSE':discrepancy/discrepancy_se,'raw_coordinate_ESS_for_mean_MCSE':raw_ess,
        'covariance_standardised_frobenius':float(np.linalg.norm((s['covariance']-native['covariance'])/sd[:,None]/sd[None,:],'fro')),
        'quantile_standardised_max':float(np.max(abs(s['quantiles']-native['quantiles'])/sd)),
        'abandoned_development_excluded_from_final_dependencies':True,'full_study_ledger':str(HERE/'native_receipt_audit.json')}


def physical_summary(noise_seed):
    ref=load_reference(noise_seed);case=config()['case'];lo=np.array(case['lower']);hi=np.array(case['upper']);width=hi-lo
    summary=weighted_summary(ref['z'],ref['weights']);cov=np.asarray(summary['covariance']);sd=np.sqrt(np.diag(cov))
    records=[]
    for j,name in enumerate(case['parameter_names']):
        q=lo[j]+np.asarray(summary['quantiles'])[:,j]*width[j]
        records.append({'name':name,'mean':float(lo[j]+summary['mean'][j]*width[j]),'sd':float(sd[j]*width[j]),
            'quantile_2.5_50_97.5':q.tolist(),'95pct_interval_to_prior_width':float((q[2]-q[0])/width[j]),
            'generating_value_posthoc':case['truth'][j],'generating_value_inside_95pct_interval':bool(q[0]<=case['truth'][j]<=q[2])})
    n=len(ref['z']);nfirst=sum(x['n'] for x in ref['summary']['batches'][:len(ref['summary']['batches'])//2]);halves=[]
    for sl in [slice(0,nfirst),slice(nfirst,n)]:
        wh,eh,zh=importance_weights(ref['logp'][sl],ref['logq'][sl]);sh=weighted_summary(ref['z'][sl],wh)
        halves.append({'ess':eh,'logZ':zh,'summary':sh})
    qdelta=abs(np.asarray(halves[0]['summary']['quantiles'])-halves[1]['summary']['quantiles'])/sd
    covdelta=(np.asarray(halves[0]['summary']['covariance'])-halves[1]['summary']['covariance'])/sd[:,None]/sd[None,:]
    stability={'independent_halves':halves,'half_quantile_difference_standardised':qdelta,
        'half_quantile_difference_standardised_max':float(np.max(qdelta)),
        'half_covariance_difference_standardised_frobenius':float(np.linalg.norm(covdelta,'fro')),
        'half_mean_difference_standardised_max':float(np.max(abs(np.asarray(halves[0]['summary']['mean'])-halves[1]['summary']['mean'])/sd)),
        'half_logZ_difference':abs(halves[0]['logZ']-halves[1]['logZ']),
        'logZ_MCSE_delta':float(np.sqrt(max((n*np.sum(ref['weights']**2)-1)/(n-1),0.))),
        'mean_MCSE_delta':np.sqrt(n/(n-1)*np.sum(ref['weights'][:,None]**2*(ref['z']-summary['mean'])**2,axis=0))}
    previous=HERE/f'reference_{noise_seed}'/'reference_before_extension'/'reference_summary.json'
    if previous.exists():
        old=json.loads(previous.read_text());ss=old['weighted_summary']
        stability['population_growth']={'old_N':old['n'],'new_N':n,'old_ESS':old['ess'],'new_ESS':ref['summary']['ess'],
            'mean_difference_SD_max':float(np.max(abs(np.asarray(ss['mean'])-summary['mean'])/sd)),
            'covariance_difference_standardised_frobenius':float(np.linalg.norm((np.asarray(ss['covariance'])-cov)/sd[:,None]/sd[None,:],'fro')),
            'quantile_difference_SD_max':float(np.max(abs(np.asarray(ss['quantiles'])-summary['quantiles'])/sd)),
            'logZ_difference':ref['summary']['logZ']-old['logZ'],
            'scope':'Nested population-size stability; independent-half checks are reported separately.'}
    result={'parameter_records':records,'unit_covariance':cov,'posterior_correlation':cov/sd[:,None]/sd[None,:],
        'reference_stability':stability,
        'native_reference_ESS':ref['summary']['ess'],'scope':'Virtual-data inference; generating coefficient coverage is posthoc and does not establish experimental validity.'}
    save_json(HERE/f'reference_{noise_seed}'/'physical_posterior.json',result)
    return result


def aggregate():
    import csv
    rows=[];sampling=[]
    for noise_seed in [20261116,20261117]:
        if not (HERE/f'reference_{noise_seed}'/'reference_population.npz').exists():continue
        ref=load_reference(noise_seed);native=weighted_summary(ref['z'],ref['weights']);sd=np.sqrt(np.diag(native['covariance']))
        for p in sorted((HERE/f'designs_{noise_seed}').glob('*/training_summary.json')):
            r=json.loads(p.read_text());m=r['metrics'];rows.append({
                'observation_seed':noise_seed,'design_seed':r['seed'],'strategy':r['strategy'],
                'max_abs_mean_standardised':m['max_abs_mean_standardised'],
                'covariance_standardised_frobenius':m['covariance_standardised_frobenius'],
                'quantile_standardised_max':m['quantile_standardised_max'],
                'KL_native_to_GPmean':m['KL_native_to_GPmean'],'KL_GPmean_to_native':m['KL_GPmean_to_native'],
                'KL_reliable':m['KL_reliable'],'surrogate_IS_ESS':m['surrogate_IS_ess'],
                'actual_native_histories':r['cost']['native_histories'],'history_requests':r['cost']['history_requests'],
                'actual_native_CPU_seconds':r['cost']['native_cost_seconds_actual'],
                'logical_cold_native_CPU_seconds':r['cost']['native_cost_seconds_cold'],
                'python_CPU_seconds':r['python_cpu_seconds'],'wall_seconds':r['wall_seconds']})
        for mode in ['da','mh']:
            p=HERE/f'{mode}_{noise_seed}'/'sampling_summary.json'
            if not p.exists():continue
            r=json.loads(p.read_text());a=np.load(p.with_name('chains.npz'));chain=a['unit_chains'][:,int(a['burn']):];flat=chain.reshape(-1,6);s=weighted_summary(flat,np.full(len(flat),1/len(flat)))
            if p.with_name('final_sampling_dependencies.json').exists():
                sampling.append(final_gp_sampling_row(noise_seed,mode,r,ref));continue
            warm=json.loads(p.with_name('original_proposal_warmup.json').read_text())
            adap=json.loads(p.with_name('own_startup_adaptation_cost.json').read_text())
            failed_path=p.with_name('discarded_sampling_warmup_cost.json');failed=json.loads(failed_path.read_text()) if failed_path.exists() else None
            failed_native=failed['cost']['native_cost_seconds_cold'] if failed else 0.
            failed_histories=failed['cost']['native_histories'] if failed else 0
            failed_python_known=failed.get('completed_chunk_python_cpu_seconds',0.) if failed else 0.
            density_check_path=p.with_name('frozen_proposal_density_check.json');density_check=json.loads(density_check_path.read_text()) if density_check_path.exists() else {}
            density_python=density_check.get('python_cpu_seconds',0.)
            native_cpu=r['cost']['native_cost_seconds_cold']+warm['cost']['native_cost_seconds_cold']+adap['native_cost_seconds_cold']+failed_native
            native_calls=r['cost']['native_histories']+warm['cost']['native_histories']+adap['native_histories']+failed_histories
            training=json.loads((HERE/f'designs_{noise_seed}'/'seed17_conditional'/'training_summary.json').read_text())
            training_cpu=training['cost']['native_cost_seconds_cold'] if mode=='da' else 0.
            d=r['diagnostics']
            ledger=deployment_history_ledger(noise_seed,mode);unique_native_cpu=ledger['logical_cold_native_CPU_seconds_unique_history_union']
            sampling.append({'observation_seed':noise_seed,'method':mode,'converged':d['converged'],
                'coordinate_and_mechanism_rhat_max':d['rhat_max'],'coordinate_and_mechanism_ESS_min':d['ess_min'],
                'all_diagnostics':d['diagnostics'],'steps_per_chain':r['steps_per_chain'],'acceptance':r['acceptance'],
                'stage1_acceptance':r['stage1_acceptance'],'native_calls_sampling':r['cost']['native_histories'],
                'exact_target_attempts':r['exact_calls'],'native_CPU_sampling':r['cost']['native_cost_seconds_cold'],
                'native_CPU_own_startup':warm['cost']['native_cost_seconds_cold']+adap['native_cost_seconds_cold']+failed_native,
                'native_CPU_discarded_failed_sampling_warmup':failed_native,
                'native_CPU_startup_and_sampling':native_cpu,'native_attempts_startup_and_sampling':native_calls,
                'native_CPU_AL_training_if_used':training_cpu,'native_CPU_deployment_total':unique_native_cpu,
                'native_CPU_deployment_additive_request_charge_for_audit':native_cpu+training_cpu,
                'native_CPU_deployment_total_deduplicated':unique_native_cpu,
                'unique_required_successful_histories':ledger['unique_required_successful_histories'],
                'stage_trace_paths':ledger['trace_paths'],
                'GP_training_and_acquisition_python_CPU_if_used':training['python_cpu_seconds'] if mode=='da' else 0.,
                'own_startup_python_CPU':warm.get('python_cpu_seconds',0.)+adap.get('python_cpu_seconds',0.),
                'CPU_deployment_total':None if failed else unique_native_cpu+r['python_cpu_seconds']+warm.get('python_cpu_seconds',0.)+adap.get('python_cpu_seconds',0.)+density_python+(training['python_cpu_seconds'] if mode=='da' else 0.),
                'CPU_deployment_measured_lower_bound':unique_native_cpu+r['python_cpu_seconds']+warm.get('python_cpu_seconds',0.)+adap.get('python_cpu_seconds',0.)+density_python+failed_python_known+(training['python_cpu_seconds'] if mode=='da' else 0.),
                'native_CPU_per_minimum_ESS_including_own_startup':native_cpu/d['ess_min'],
                'native_CPU_per_minimum_ESS_deployment_total':unique_native_cpu/d['ess_min'],
                'native_CPU_per_minimum_ESS_deployment_total_deduplicated':unique_native_cpu/d['ess_min'],
                'sampling_wall_seconds':r['wall_seconds'],'own_multistart_wall_seconds':warm.get('wall_seconds'),
                'own_adaptation_wall_seconds':adap.get('wall_seconds'),
                'sampling_python_CPU_seconds':r['python_cpu_seconds'],
                'Python_CPU_discarded_partial_warmup_available':False if failed else True,
                'max_abs_mean_standardised':float(np.max(abs(s['mean']-native['mean'])/sd)),
                'covariance_standardised_frobenius':float(np.linalg.norm((s['covariance']-native['covariance'])/sd[:,None]/sd[None,:],'fro')),
                'quantile_standardised_max':float(np.max(abs(s['quantiles']-native['quantiles'])/sd))})
    if rows:
        with (HERE/'design_comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(HERE/'production_summary.json',{'design_runs':len(rows),'required_design_runs':40,'designs':rows,'sampling':sampling,
        'scope':'Six continuous native density-law coefficients; virtual same-model inference; exact correction uses own independently costed startup, no validation reference covariance.',
        'efficiency_policy':'Compare complete native startup+sampling and training/GP work; no efficiency assertion without matched qualified diagnostics.'})


def export_figures():
    """Compact source-indexed physical arrays for the manuscript owner."""
    learning=[];parameters=[];curves=[];mechanisms=[];case=config()['case'];lo=np.array(case['lower']);width=np.array(case['upper'])-lo
    units={r['name']:r.get('unit','1') for r in case['parameter_settings']}
    def add_parameters(noise,method,seed,strategy,s,qualified,source):
        for j,name in enumerate(case['parameter_names']):
            parameters.append({'material':'bcc','noise_seed':noise,'method':method,'design_seed':seed,'strategy':strategy,
                'parameter':name,'unit':units.get(name,'1'),'mean':float(lo[j]+np.asarray(s['mean'])[j]*width[j]),
                'sd':float(np.sqrt(np.asarray(s['covariance'])[j,j])*width[j]),
                'q025':float(lo[j]+np.asarray(s['quantiles'])[0,j]*width[j]),
                'q50':float(lo[j]+np.asarray(s['quantiles'])[1,j]*width[j]),
                'q975':float(lo[j]+np.asarray(s['quantiles'])[2,j]*width[j]),
                'qualified':qualified,'source':str(source)})
    for noise in [20261116,20261117]:
        refdir=HERE/f'reference_{noise}'
        if not (refdir/'reference_population.npz').exists():continue
        ref=load_reference(noise);add_parameters(noise,'native_reference',0,'none',weighted_summary(ref['z'],ref['weights']),ref['summary']['status']=='complete',refdir/'reference_population.npz')
        for f in sorted((HERE/f'designs_{noise}').glob('*/training_summary.json')):
            r=json.loads(f.read_text());add_parameters(noise,'GPmean',r['seed'],r['strategy'],r['metrics']['surrogate_summary'],r['metrics']['KL_reliable'],f)
            for epoch in range(25):
                m=r['queries'][epoch]['metrics_before'] if epoch<24 else r['metrics']
                if epoch==0:
                    cp=r['pilot_checkpoint'];cost=cp['cost'];python=cp['python_cpu_seconds'];wall=cp['wall_seconds']
                else:
                    q=r['queries'][epoch-1];cost=q['cost_snapshot'];python=q['cumulative_python_cpu_seconds'];wall=q['cumulative_wall_seconds']
                learning.append({'material':'bcc','noise_seed':noise,'design_seed':r['seed'],'strategy':r['strategy'],
                    'additional_histories':epoch,'calibration_history_budget':56+epoch,
                    'KL_native_to_GPmean':m['KL_native_to_GPmean'],'KL_native_to_GPmean_MCSE':m.get('KL_native_to_GPmean_MCSE_delta'),
                    'KL_GPmean_to_native':m['KL_GPmean_to_native'],'KL_GPmean_to_native_MCSE':m.get('KL_GPmean_to_native_MCSE_delta'),
                    'KL_reliable':m['KL_reliable'],'mean_bias_SD_max':m['max_abs_mean_standardised'],
                    'native_posterior_centered_log_error_risk':m.get('native_posterior_centered_log_error_risk'),
                    'native_posterior_centered_log_error_risk_MCSE':m.get('native_posterior_centered_log_error_risk_MCSE_delta'),
                    'native_posterior_centered_log_error_risk_reliable':m.get('native_posterior_centered_log_error_risk_reliable'),
                    'covariance_error_standardised_frobenius':m['covariance_standardised_frobenius'],
                    'quantile_error_SD_max':m['quantile_standardised_max'],'surrogate_IS_ESS':m['surrogate_IS_ess'],
                    'native_cold_CPU_seconds':cost['native_cost_seconds_cold'],'native_actual_CPU_seconds':cost['native_cost_seconds_actual'],
                    'Python_CPU_seconds':python,'wall_seconds':wall,'source':str(f),'GP_checkpoint_epoch':epoch})
        for mode in ['da','mh']:
            f=HERE/f'{mode}_{noise}'/'chains.npz'
            if f.exists():
                a=np.load(f);z=a['unit_chains'][:,int(a['burn']):].reshape(-1,6);sm=json.loads(f.with_name('sampling_summary.json').read_text())
                add_parameters(noise,mode,17,'conditional' if mode=='da' else 'none',weighted_summary(z,np.ones(len(z))/len(z)),sm['diagnostics']['converged'],f)
        pred=HERE/f'prediction_{noise}'/'prediction_summary.json'
        if pred.exists():
            a=json.loads(pred.read_text());grid=np.linspace(case['strain_min'],case['strain_end'],21)
            entries=[('native_reference',0,'none',a['native_reference_prediction_mean_MPa'],a['native_reference_prediction_quantiles_MPa'],True)]
            entries += [('GPmean',r['seed'],r['strategy'],r['prediction_mean_MPa'],r['prediction_quantiles_MPa'],r['reliable_surrogate_comparison']) for r in a['strategies']]
            entries += [(r['method'],17,'conditional' if r['method']=='da' else 'none',r['prediction_mean_MPa'],r['prediction_quantiles_MPa'],r['diagnostics_converged']) for r in a['corrected_predictions']]
            for method,seed,strategy,mean,q,ok in entries:
                for i,strain in enumerate(grid):curves.append({'material':'bcc','noise_seed':noise,'method':method,'design_seed':seed,'strategy':strategy,
                    'task':'plane_strain','strain':strain,'mean_MPa':mean[i],'latent_q025_MPa':q[0][i],'latent_q50_MPa':q[1][i],'latent_q975_MPa':q[2][i],
                    'qualified':ok,'source':str(pred)})
    write_csv(HERE/'learning_metrics.csv',learning);write_csv(HERE/'posterior_physical_parameters.csv',parameters);write_csv(HERE/'heldout_curves.csv',curves)
    save_json(HERE/'figure_export_manifest.json',{'learning_rows':len(learning),'posterior_parameter_rows':len(parameters),'heldout_curve_rows':len(curves),
        'learning_scope':'Every retained GP checkpoint from0 to24complete additional histories; scores integrate against qualified independent original-likelihood populations; validation integration excluded from training CPU.',
        'bounds_scope':'Latent response intervals, excluding future observation noise.'})


def export_native_reference_curves():
    """All original-reference calibration/holdout curves, with no native calls."""
    generated=np.load(HERE/'generating_curves.npz');scale=config()['case']['tau_ref_MPa'];all_rows=[];calibration_rows=[];sources={}
    for noise in [20261116,20261117]:
        ref=load_reference(noise);directory=HERE/f'prediction_{noise}';observed=np.load(HERE/f'observation_{noise}'/'observations.npz')
        slices=json.loads((HERE/f'observation_{noise}'/'observation_manifest.json').read_text())['slices']
        for task in ['tension_x','shear_xy','plane_strain']:
            path=directory/('reference_native_prediction.npz' if task=='plane_strain' else f'native_reference_{task}_mechanism_density.npz')
            data=np.load(path);assert np.array_equal(data['z'],ref['z'])
            values=data['prediction']*scale if task=='plane_strain' else data['stress_MPa']
            summary=weighted_summary(values,ref['weights']);grid=generated['strain'];truth=generated[task]*scale
            measurements=None if task=='plane_strain' else observed['values'][slice(*slices[task])]*scale
            digest=hashlib.sha256(path.read_bytes()).hexdigest();sources[str(path)]={'sha256':digest,'population':len(ref['z']),'weighted_ESS':ref['summary']['ess']}
            for i,strain in enumerate(grid):
                row={'material':'bcc','task':task,'strain':float(strain),'mean_MPa':float(summary['mean'][i]),
                    'latent_q025_MPa':float(summary['quantiles'][0,i]),'latent_q50_MPa':float(summary['quantiles'][1,i]),'latent_q975_MPa':float(summary['quantiles'][2,i]),
                    'generating_stress_MPa':float(truth[i]),'observed_stress_MPa':'' if measurements is None else float(measurements[i]),
                    'noise_seed':noise,'noise_replicate':1 if noise==20261116 else 2,'qualified':ref['summary']['status']=='complete' and ref['summary']['ess']>=400,
                    'data_role':'prediction' if task=='plane_strain' else 'calibration','reference_population':len(ref['z']),'reference_ESS':ref['summary']['ess'],
                    'source':str(path),'source_sha256':digest,'reference_population_source':str(HERE/f'reference_{noise}'/'reference_population.npz')}
                all_rows.append(row)
                if task!='plane_strain':calibration_rows.append(row)
    files={'native_reference_calibration_curves.csv':calibration_rows,'native_predictive_curves.csv':all_rows}
    manifest_path=HERE/'figure_export_manifest.json';manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault('exports',{})
    for name,rows in files.items():
        path=HERE/name;write_csv(path,rows);manifest['exports'][name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(rows)}
    manifest['native_reference_curve_sources']=sources;manifest['native_reference_curve_scope']='Exact weighted full native-reference populations for all three loading paths, both noise datasets; latent parameter-uncertainty quantiles exclude future observation noise. Generating stresses are labelled posthoc virtual data-generation responses.'
    manifest['native_reference_curve_export_native_calls']=0;save_json(manifest_path,manifest)


def mechanism_curves(noise_seed,workers=4):
    target=target_for(noise_seed);target.phase='posthoc_mechanism_curve_export';ref=load_reference(noise_seed);out=HERE/f'prediction_{noise_seed}';out.mkdir(exist_ok=True)
    grid=np.linspace(target.case['strain_min'],target.case['strain_end'],21);rows=[];stress_rows=[];event0=len(target.runner.events)
    populations=[('native_reference',ref['z'],ref['weights'],True,str(HERE/f'reference_{noise_seed}'/'reference_population.npz'))]
    for mode in ['da','mh']:
        f=HERE/f'{mode}_{noise_seed}'/'chains.npz'
        if not f.exists():continue
        a=np.load(f);z=a['unit_chains'][:,int(a['burn']):].reshape(-1,6);ids=np.linspace(0,len(z)-1,min(1024,len(z)),dtype=int);z=z[ids]
        sm=json.loads(f.with_name('sampling_summary.json').read_text());populations.append((mode,z,np.ones(len(z))/len(z),sm['diagnostics']['converged'],str(f)))
    for method,z,w,qualified,source in populations:
        member_target=target
        if method in ('da','mh') and (HERE/f'{method}_{noise_seed}'/'final_sampling_dependencies.json').exists():
            from final_sampling_bcc import observed_target
            member_target=observed_target(noise_seed,method);member_target.phase='posthoc_mechanism_curve_export'
        for task in target.tasks:
            values=np.zeros((len(z),21,3));stresses=np.zeros((len(z),21));valid=np.flatnonzero(w>0)
            def evaluate(i):
                response=member_target.evaluate(member_target.space.physical(z[i]),task)
                eps=kinematic_strain(response['native_stress'][:,2:8]);density=response['dislocation_density'][:,1:4]
                return i,np.column_stack([np.interp(grid,eps,density[:,j]) for j in range(3)]),response['vector']*target.case['tau_ref_MPa']
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i,d,stress in pool.map(evaluate,valid):values[i]=d;stresses[i]=stress
            np.savez_compressed(out/f'{method}_{task["name"]}_mechanism_density.npz',z=z,weights=w,grid=grid,density=values,stress_MPa=stresses)
            sstress=weighted_summary(stresses,w)
            for i,strain in enumerate(grid):stress_rows.append({'material':'bcc','noise_seed':noise_seed,'method':method,'task':task['name'],'strain':strain,
                'mean_MPa':sstress['mean'][i],'latent_q025_MPa':sstress['quantiles'][0,i],'latent_q50_MPa':sstress['quantiles'][1,i],
                'latent_q975_MPa':sstress['quantiles'][2,i],'observed_MPa':target.obs.values[target.slices[task['path']]][i]*20,
                'qualified':qualified,'source_population':source,'native_source':'STR_STR.OUT Svm / interpolated kinematic equivalent strain; observation values from saved Gaussian-correlated synthetic dataset.'})
            for j,name in enumerate(['forest_density','debris_density','total_density']):
                s=weighted_summary(values[:,:,j],w)
                for i,strain in enumerate(grid):rows.append({'material':'bcc','noise_seed':noise_seed,'method':method,'task':task['name'],'strain':strain,
                    'mechanism_observable':name,'unit':'m^-2','mean':s['mean'][i],'latent_q025':s['quantiles'][0,i],
                    'latent_q50':s['quantiles'][1,i],'latent_q975':s['quantiles'][2,i],'qualified':qualified,'source_population':source,
                    'native_source':'DIS_DEN.OUT: forest is the phase-volume-weighted sum over12systems of the single{110}<111>BCCmode; debris is the shared per-grain density averaged overphase; total is their sum, in m^-2. Grid mapping uses native tensor-increment kinematic equivalent strain.'})
    write_csv(out/'mechanism_curves.csv',rows);write_csv(out/'calibration_stress_curves.csv',stress_rows)
    save_json(out/'mechanism_curve_cost.json',target.cost_snapshot(event0));target.save_events(out/'mechanism_native_events.json.gz',event0)


def predictions(noise_seed,workers=4):
    target=target_for(noise_seed);ref=load_reference(noise_seed);out=HERE/f'prediction_{noise_seed}';out.mkdir(exist_ok=True)
    t=next(t for t in target.case['tasks'] if t['role']=='prediction');event0=len(target.runner.events);started=time.perf_counter()
    valid=np.array([target.space.valid(z) for z in ref['z']]);ys=np.zeros((len(ref['z']),target.case['stress_samples']))
    existing=out/'reference_native_prediction.npz'
    old_count=0
    if existing.exists():
        old=np.load(existing);old_count=len(old['z']);assert np.array_equal(old['z'],ref['z'][:old_count])
        ys[:old_count]=old['prediction']
    if old_count<len(ref['z']):
        ids=np.flatnonzero(valid & (np.arange(len(valid))>=old_count))
        def evaluate(i):return i,target.evaluate(target.space.physical(ref['z'][i]),t)['vector']
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i,y in pool.map(evaluate,ids):ys[i]=y
        np.savez_compressed(existing,z=ref['z'],weights=ref['weights'],prediction=ys,valid=valid)
    s=weighted_summary(ys,ref['weights']);reports=[]
    for seed in [17,29,43,61,89]:
        for strategy in ['conditional','density','joint','space_filling']:
            directory=HERE/f'designs_{noise_seed}'/f'seed{seed}_{strategy}'
            if not (directory/'training_summary.json').exists():continue
            problem=load_problem(target,directory);approx=__import__('production_common')._surrogate_log_batch(problem,ref['z'])
            w,ess,logz=importance_weights(approx,ref['logq']);a=weighted_summary(ys,w)
            reports.append({'seed':seed,'strategy':strategy,'surrogate_posterior_IS_ess':ess,
                'prediction_mean_rmse_MPa':float(np.sqrt(np.mean((a['mean']-s['mean'])**2)))*20,
                'prediction_quantile_max_abs_MPa':float(np.max(abs(a['quantiles']-s['quantiles'])))*20,
                'prediction_mean_MPa':a['mean']*20,'prediction_quantiles_MPa':a['quantiles']*20,
                'reliable_surrogate_comparison':qualified_metrics(problem,ref)['KL_reliable']})
    corrected=[]
    for mode in ['da','mh']:
        directory=HERE/f'{mode}_{noise_seed}'
        if not (directory/'sampling_summary.json').exists():continue
        sm=json.loads((directory/'sampling_summary.json').read_text());a=np.load(directory/'chains.npz');burn=int(a['burn']);chains=a['unit_chains'][:,burn:]
        # Prediction quadrature only; chain diagnostics use all unthinned states.
        flat=chains.reshape(-1,target.space.d);ids=np.linspace(0,len(flat)-1,min(1024,len(flat)),dtype=int);z=flat[ids]
        eventj=len(target.runner.events);wallj=time.perf_counter()
        predfile=out/f'{mode}_native_prediction.npz'
        if predfile.exists():yp=np.load(predfile)['prediction']
        else:
            unique,inverse=np.unique(z,axis=0,return_inverse=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                unique_prediction=np.asarray(list(pool.map(lambda x:target.evaluate(target.space.physical(x),t)['vector'],unique)))
            yp=unique_prediction[inverse]
            np.savez_compressed(predfile,z=z,prediction=yp,chain_flat_indices=ids)
        sc=weighted_summary(yp,np.ones(len(yp))/len(yp))
        corrected.append({'method':mode,'diagnostics_converged':sm['diagnostics']['converged'],'prediction_draws':len(yp),
            'prediction_mean_rmse_MPa':float(np.sqrt(np.mean((sc['mean']-s['mean'])**2)))*20,
            'prediction_quantile_max_abs_MPa':float(np.max(abs(sc['quantiles']-s['quantiles'])))*20,
            'prediction_mean_MPa':sc['mean']*20,'prediction_quantiles_MPa':sc['quantiles']*20,
            'cost':target.cost_snapshot(eventj),'wall_seconds':time.perf_counter()-wallj,
            'quadrature':'Evenly spaced retained chain indices for prediction only; convergence diagnostics use every retained chain state.'})
    result={'native_reference_prediction_mean_MPa':s['mean']*20,'native_reference_prediction_quantiles_MPa':s['quantiles']*20,
        'native_reference_weighted_ESS':ref['summary']['ess'],'strategies':reports,'corrected_predictions':corrected,
        'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-started,
        'scope':'Held-out plane-strain load path, same prescribed virtual constitutive model and specimen orientation identity.'}
    save_json(out/'prediction_summary.json',result)
    prediction_creation_ledger(target,out)


def prediction_creation_ledger(target,out):
    """Recover actual prediction CPU across cached retries and duplicate races."""
    task=next(t for t in target.case['tasks'] if t['role']=='prediction');keys={}
    for method,file in [('native_reference','reference_native_prediction.npz'),('da','da_native_prediction.npz'),('mh','mh_native_prediction.npz')]:
        path=Path(out)/file
        if not path.exists():continue
        a=np.load(path);keys[method]={target.runner.cache_key(target.space.physical(z),task) for z in a['z'] if target.space.valid(z)}
    union=set().union(*keys.values());receipts=[]
    for f in target.runner.cache.glob('*/receipt.json'):
        r=json.loads(f.read_text())
        if r['cache_key'] in union:receipts.append(r)
    grouped={}
    for r in receipts:grouped.setdefault(r['cache_key'],[]).append(r)
    reports=[]
    for method,required in keys.items():
        attempts=[r for key in required for r in grouped.get(key,[])];successful=[r for r in attempts if r['success']]
        first=[]
        for key in required:
            available=[r for r in grouped.get(key,[]) if r['success']]
            if not available:raise RuntimeError('Prediction history missing from receipt ledger: '+key)
            first.append(min(available,key=lambda r:(Path(r['run_dir'])/'vpsc8.in').stat().st_mtime))
        reports.append({'method':method,'unique_required_histories':len(required),'actual_native_attempts':len(attempts),
            'successful_native_attempts':len(successful),'duplicate_native_creation_attempts':len(successful)-len(required),
            'native_CPU_seconds_actual':sum(r.get('cpu_seconds') or 0. for r in attempts),
            'native_CPU_complete':all(r['cpu_time_measured'] for r in attempts),
            'native_process_wall_seconds_sum':sum(r['wall_seconds'] for r in attempts),
            'memoised_cold_CPU_seconds_unique_required_histories':sum(r['creation_cost_seconds'] for r in first)})
    save_json(Path(out)/'prediction_native_creation_ledger.json',{'methods':reports,
        'actual_native_attempts_union':len(receipts),'native_CPU_seconds_actual_union':sum(r.get('cpu_seconds') or 0. for r in receipts),
        'scope':'Posthoc original-solver prediction/validation only. Creation receipts preserve computation performed before a postprocessing retry; repeated-state cache-key union records memoised cold work separately. Not included in retained-sampling deployment costs.'})


def mismatch(noise_seed,workers=4):
    target=target_for(noise_seed);ref=load_reference(noise_seed);out=HERE/f'mismatch_{noise_seed}';out.mkdir(exist_ok=True)
    event0=len(target.runner.events);started=time.perf_counter();valid=np.array([target.space.valid(z) for z in ref['z']]);ids=np.flatnonzero(valid)
    curves=np.zeros((len(ref['z']),len(target.obs.values)))
    def evaluate(i):return i,target.predict(ref['z'][i])[0]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,y in pool.map(evaluate,ids):curves[i]=y
    base=target.generating_responses;nominal=target.obs.covariance
    independent=np.load(HERE/'independent_texture_generating_curves.npz');alt=np.concatenate([independent[p] for p in target.paths])
    rng=np.random.default_rng(20261119);noise_obs=base+rng.multivariate_normal(np.zeros(len(base)),nominal*2.25)
    rng=np.random.default_rng(20261120);texture_obs=alt+rng.multivariate_normal(np.zeros(len(base)),nominal)
    # Paired reanalyses on one known continuous frozen proposal; no new fit is
    # initialised at prescribed values. Qualification depends on own weights.
    reports=[];arrays={'unit_states':ref['z'],'native_curves':curves,'logq':ref['logq']}
    for label,values in [('independent_texture',texture_obs),('sigma12_assumed8',noise_obs)]:
        obs=GaussianObservation(values,nominal);lp=np.full(len(curves),-np.inf)
        for i in ids:lp[i]=obs.logpdf(curves[i])
        w,ess,logz=importance_weights(lp,ref['logq']);s=weighted_summary(ref['z'],w)
        native_s=weighted_summary(ref['z'],ref['weights']);sd=np.sqrt(np.diag(native_s['covariance']))
        halves=[]
        for sl in [slice(0,len(w)//2),slice(len(w)//2,len(w))]:
            wh,eh,zh=importance_weights(lp[sl],ref['logq'][sl]);sh=weighted_summary(ref['z'][sl],wh)
            halves.append({'ess':eh,'logZ':zh,'mean':sh['mean']})
        mean_delta=float(np.max(abs(np.asarray(halves[0]['mean'])-halves[1]['mean'])/np.sqrt(np.maximum(np.diag(s['covariance']),1e-10))))
        qualified=ess>=400 and min(h['ess'] for h in halves)>=400/3 and abs(halves[0]['logZ']-halves[1]['logZ'])<.2 and mean_delta<.2
        reports.append({'case':label,'weighted_ESS':ess,'reference_qualified':qualified,'logZ':logz,'summary':s,
            'max_mean_shift_from_main_noise_replicate_posterior_sd':float(np.max(abs(s['mean']-native_s['mean'])/sd)),
            'comparison_interpretation':'Independent measurement realization: posterior shifts combine the stated mismatch and changed noise draw. Noiseless texture-response differences separately isolate texture in preparation.json.',
            'independent_halves':halves,'half_mean_discrepancy_sigma':mean_delta,
            'assumed_noise_MPa':8.,'generating_noise_MPa':12. if label=='sigma12_assumed8' else 8.,
            'generating_texture_seed':20261118 if label=='independent_texture' else 20261115,
            'noise_seed':20261119 if label=='sigma12_assumed8' else 20261120})
        arrays[label+'_observation']=values;arrays[label+'_weights']=w;arrays[label+'_logp']=lp
    # Independent repeated noise-only predictive coverage under sigma mismatch.
    noise_rng=np.random.default_rng(20261121);error=noise_rng.multivariate_normal(np.zeros(len(base)),nominal*2.25,size=2000)
    band=norm.ppf(.975)*np.sqrt(np.diag(nominal));coverage=float(np.mean(abs(error)<=band))
    np.savez_compressed(out/'mismatch_population.npz',**arrays)
    save_json(out/'mismatch_summary.json',{'cases':reports,'noise_only_marginal_95pct_coverage':coverage,
        'noise_only_analytic_coverage':float(2*norm.cdf(norm.ppf(.975)/1.5)-1),'noise_replications':2000,
        'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-started,
        'source':'cases.orientations produces independent Haar SO(3) specimens; likelihood.history_covariance specifies the correlated error family. Both studies retain native law20 and fixed/free physical coefficients.',
        'scope':'Virtual same-model-family mismatch evidence only; reweighted posterior qualification is reported for each target separately.'})


def combined_mismatch():
    """Independent frozen proposals improve virtual-mismatch validation only."""
    seeds=[20261116,20261117];refs=[load_reference(s) for s in seeds]
    arrays=[np.load(HERE/f'mismatch_{s}'/'mismatch_population.npz') for s in seeds]
    z=np.vstack([a['unit_states'] for a in arrays]);sizes=np.array([len(a['unit_states']) for a in arrays]);total=sizes.sum()
    from scipy.special import logsumexp
    logq=logsumexp(np.asarray([r['proposal'].logpdf(z)+np.log(n/total) for r,n in zip(refs,sizes)]),axis=0)
    first=np.r_[np.arange(sizes[0]//2),sizes[0]+np.arange(sizes[1]//2)];second=np.setdiff1d(np.arange(total),first)
    case=config()['case'];lower=np.asarray(case['lower']);width=np.asarray(case['upper'])-lower;reports=[];saved={'z':z,'mixture_logq':logq}
    for label in ['independent_texture','sigma12_assumed8']:
        assert np.array_equal(arrays[0][label+'_observation'],arrays[1][label+'_observation'])
        lp=np.concatenate([a[label+'_logp'] for a in arrays]);w,ess,lz=importance_weights(lp,logq);s=weighted_summary(z,w);sd=np.sqrt(np.diag(s['covariance']));halves=[]
        for ids in [first,second]:
            wh,eh,zh=importance_weights(lp[ids],logq[ids]);sh=weighted_summary(z[ids],wh);halves.append({'ess':eh,'logZ':zh,'summary':sh})
        mean_diff=float(np.max(abs(np.asarray(halves[0]['summary']['mean'])-halves[1]['summary']['mean'])/sd))
        logz_diff=abs(halves[0]['logZ']-halves[1]['logZ']);qualified=ess>=400 and min(h['ess'] for h in halves)>=400/3 and mean_diff<.2 and logz_diff<.2
        physical={'mean':lower+s['mean']*width,'sd':np.sqrt(np.diag(s['covariance']))*width,'quantiles':lower+s['quantiles']*width,
            'parameter_names':case['parameter_names']}
        reports.append({'target':label,'population':int(total),'weighted_ESS':ess,'qualified':qualified,'logZ':lz,
            'independent_halves':halves,'half_mean_difference_SD_max':mean_diff,'half_logZ_difference':logz_diff,
            'physical_posterior':physical,'scope':'Frozen-proposal posthoc virtual-mismatch validation; no proposal/acquisition/retained-chain tuning.'})
        saved[label+'_weights']=w;saved[label+'_logp']=lp
    np.savez_compressed(HERE/'combined_mismatch_population.npz',**saved)
    save_json(HERE/'combined_mismatch_summary.json',{'cases':reports,'source_populations':[str(HERE/f'mismatch_{s}'/'mismatch_population.npz') for s in seeds],
        'proposal_density':'Known deterministic mixture with sample-count weights of the two independently frozen original-likelihood reference proposals.',
        'half_split':'Each independent aggregate half contains half the draws from each frozen proposal, preserving identical mixture allocations.',
        'native_calls':0,'used_for_design_or_sampling':False})


def mechanism_moments(noise_seed):
    """Evaluate fixed native-defined weak summaries, never used for design."""
    target=target_for(noise_seed);ref=load_reference(noise_seed);p=ref['weights'];z=ref['z'];n=len(z)
    S=np.load(HERE/'conditional_sensitivities.npz')['generating_posthoc__step0.04'];groups=[]
    for name,indices in target.case['groups'].items():
        information=conditional_information(S,indices);psi,W,eigen=weak_summary(z,information,indices,p)
        groups.append({'name':name,'information':information,'psi':psi,'W':W,'eigenvalues':eigen,'raw_weight':1/(1+max(0.,eigen[0]))})
    denominator=sum(g['raw_weight'] for g in groups)
    for g in groups:g['weight']=g['raw_weight']/denominator
    records=[]
    import production_common as common
    for directory in sorted((HERE/f'designs_{noise_seed}').glob('seed*')):
        path=directory/'training_summary.json'
        if not path.exists():continue
        r=json.loads(path.read_text());problem=load_problem(target,directory);lp=common._surrogate_log_batch(problem,z);q,ess,logz=importance_weights(lp,ref['logq']);parts=[];total_squared=0.
        for g in groups:
            psi=g['psi'];mean_p=p@psi;mean_q=q@psi;delta=mean_q-mean_p
            influence=q[:,None]*(psi-mean_q)-p[:,None]*(psi-mean_p);cov=n/(n-1)*(influence.T@influence)
            squared=max(float(delta@g['W']@delta),0.);error=np.sqrt(squared)
            gradient=g['W']@delta/max(error,1e-30);se=float(np.sqrt(max(gradient@cov@gradient,0.)))
            parts.append({'group':g['name'],'normalised_moment_error':error,'MCSE_delta':se,'moment_differences':delta,
                'summary_components':psi.shape[1],'conditional_eigenvalues':g['eigenvalues'],'group_weight':g['weight']})
            total_squared+=g['weight']*squared
        records.append({'design_seed':r['seed'],'strategy':r['strategy'],'normalised_weak_moment_error':float(np.sqrt(total_squared)),
            'groups':parts,'posterior_qualified':r['metrics']['KL_reliable'],'GP_posterior_IS_ESS':ess,'source':str(path)})
    save_json(HERE/f'mechanism_moment_comparison_{noise_seed}.json',{'records':records,'native_calls':0,
        'definition':'Weak linear group coordinates plus squared weak-subspace radius, centred/scaled under the native posterior; common native conditional information at the labelled generating point and FDstep0.04. Aggregate is inverse-weak-information weighted moment-error norm.',
        'truth_usage':'Posthoc metric only; never used for acquisition, proposal fitting, initialisation or retained sampling.',
        'source_information':str(HERE/'conditional_sensitivities.npz'),'reference_population':str(HERE/f'reference_{noise_seed}'/'reference_population.npz'),
        'MCSE_scope':'Paired self-normalised importance delta method for group moment differences; scaling/information matrices treated as fixed plug-in diagnostics.'})


def audit():
    started=time.perf_counter();receipts=[];errors=[];compressed=0
    for f in HERE.rglob('receipt.json'):
        r=json.loads(f.read_text());run=f.parent
        for name,digest in r.get('input_sha256',{}).items():
            p=run/name
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:errors.append(str(p))
        response=run/'response.npz'
        if r.get('success') and (not response.exists() or hashlib.sha256(response.read_bytes()).hexdigest()!=r['response_sha256']):errors.append(str(response))
        for name,digest in r.get('output_sha256',{}).items():
            p=run/name
            if p.exists():got=hashlib.sha256(p.read_bytes()).hexdigest()
            elif p.with_name(name+'.gz').exists():got=hashlib.sha256(gzip.decompress(p.with_name(name+'.gz').read_bytes())).hexdigest();compressed+=1
            else:got=None
            if got!=digest:errors.append(str(p))
        receipts.append(r)
    result={'verified':not errors,'native_attempt_receipts':len(receipts),'accepted_attempts':sum(r.get('success',False) for r in receipts),
        'failed_attempts':sum(not r.get('success',False) for r in receipts),
        'deliberately_interrupted_native_attempts':sum(r.get('returncode')==-2 for r in receipts),
        'numerical_or_process_failures_excluding_deliberate_interruptions':sum(not r.get('success',False) and r.get('returncode')!=-2 for r in receipts),
        'unique_response_cache_keys':len({r['cache_key'] for r in receipts if r.get('success')}),
        'native_cpu_seconds_measured_lower_bound_all_new_computation':sum(r.get('cpu_seconds') or 0. for r in receipts),
        'native_CPU_total_complete':all(r.get('cpu_time_measured',False) for r in receipts),
        'native_cpu_unavailable_attempts':sum(not r.get('cpu_time_measured',False) for r in receipts),
        'wall_proxy_cost_seconds_for_unavailable_CPU':sum(r.get('cost_seconds',0.) for r in receipts if not r.get('cpu_time_measured',False)),
        'native_process_cost_seconds_all_actual_measurement_bases':sum(r.get('cost_seconds',0.) for r in receipts),
        'native_cost_bases':sorted({r.get('cost_basis') for r in receipts}),
        'native_process_wall_seconds_sum':sum(r.get('wall_seconds',0.) for r in receipts),'compressed_output_hashes_verified':compressed,
        'executable_sha256_set':sorted({r['executable_sha256'] for r in receipts}),
        'errors':errors,'wall_seconds':time.perf_counter()-started,
        'scope':'All newly generated BCC cache directories, including observation generation, precomputed pilots, validation reference, active design, own startup, chains and posthoc audits. No prior output was removed.'}
    save_json(HERE/'native_receipt_audit.json',result)
    if errors:raise RuntimeError(errors[:10])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['physical','prediction','mismatch','audit','aggregate','export','mechanism','combined_mismatch','mechanism_moments','native_curves']);p.add_argument('--noise-seed',type=int,default=20261116);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.stage=='physical':physical_summary(args.noise_seed)
    elif args.stage=='prediction':predictions(args.noise_seed,args.workers)
    elif args.stage=='mismatch':mismatch(args.noise_seed,args.workers)
    elif args.stage=='aggregate':aggregate()
    elif args.stage=='export':export_figures()
    elif args.stage=='mechanism':mechanism_curves(args.noise_seed,args.workers)
    elif args.stage=='combined_mismatch':combined_mismatch()
    elif args.stage=='mechanism_moments':mechanism_moments(args.noise_seed)
    elif args.stage=='native_curves':export_native_reference_curves()
    else:audit()
