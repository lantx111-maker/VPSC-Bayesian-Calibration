#!/usr/bin/env python3
"""Export native FCC posterior/curve evidence after the final frozen samplers.

All inference inputs are saved observed values and covariance. Generating
parameters are read only for labelled retrospective virtual-data comparisons.
The output curves are native latent responses, not GP response intervals.
"""
from run_fcc import *
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from vpsc_opt.diagnostics import _ess


def csv_file(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('No rows for '+str(path))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def saved_target(seed, cache=None):
    base=HERE/f'noise_{seed}';a=np.load(base/'observations.npz')
    m=json.loads((base/'observation_manifest.json').read_text())
    observations={'values':a['values'],'covariance':a['covariance'],
                  'generating_responses':a['generating_responses'],'slices':m['slices']}
    return NativeTarget(config()['case'],EXE,cache or HERE/'native_cache',
                        observation_seed=seed,observations=observations)


def populations(seed):
    base=HERE/f'noise_{seed}';ref=load_reference(base/'continuous_reference')
    if ref['summary']['status']!='complete':raise RuntimeError('Reference not qualified')
    result={'native_reference':{'z':ref['z'],'weights':ref['weights'],
            'source':str(base/'continuous_reference/reference_population.npz'),
            'reference':ref,'kind':'independent known-proposal importance population'}}
    for mode in ['da','mh']:
        out=base/f'corrected_{mode}';s=json.loads((out/'sampling_summary.json').read_text())
        if not s['diagnostics']['converged']:raise RuntimeError('Unqualified '+str(out))
        a=np.load(out/'chains.npz');chains=a['unit_chains'][:,int(a['burn']):]
        result[mode]={'z':chains.reshape(-1,3),'weights':np.full(chains.shape[0]*chains.shape[1],1/(chains.shape[0]*chains.shape[1])),
                      'chains':chains,'source':str(out/'chains.npz'),'sampling':s,
                      'kind':'four qualified original-likelihood Markov chains'}
    return result


def uncertainty(pop, seed, replicates=256):
    """Conditional Monte Carlo uncertainty, keeping IS and MCMC dependence."""
    z=pop['z'];w=pop['weights'];summary=weighted_summary(z,w);rng=np.random.default_rng(seed)
    means=[];covariances=[];quantiles=[]
    if 'chains' not in pop:
        for _ in range(replicates):
            # Multiplier bootstrap of original proposal draws, not posterior
            # resampling: preserves self-normalised importance uncertainty.
            bw=w*rng.exponential(size=len(w));s=weighted_summary(z,bw)
            means.append(s['mean']);covariances.append(s['covariance']);quantiles.append(s['quantiles'])
        definition='256 independent exponential-multiplier IS bootstraps conditional on the frozen proposal'
        block=None
    else:
        chains=pop['chains'];m,n,d=chains.shape
        min_ess=pop['sampling']['diagnostics']['ess_min']
        block=min(n//4,max(8,int(np.ceil(10*m*n/min_ess))))
        for _ in range(replicates):
            draws=[]
            for chain in chains:
                starts=rng.integers(n,size=int(np.ceil(n/block)))
                ids=((starts[:,None]+np.arange(block))%n).ravel()[:n]
                draws.append(chain[ids])
            zz=np.concatenate(draws);s=weighted_summary(zz,np.ones(len(zz)))
            means.append(s['mean']);covariances.append(s['covariance']);quantiles.append(s['quantiles'])
        definition='256 circular moving-block bootstraps within each of four chains; block chosen from minimum diagnostic ESS'
    return {'mean_MCSE':np.std(means,axis=0,ddof=1),
            'covariance_MCSE':np.std(covariances,axis=0,ddof=1),
            'quantile_MCSE':np.std(quantiles,axis=0,ddof=1),
            'definition':definition,'replicates':replicates,'block_length':block}


def coefficients(seed):
    base=HERE/f'noise_{seed}';t=saved_target(seed);case=t.case;rows=[];summaries={}
    scales=(t.space.upper-t.space.lower)*case['tau_ref_MPa']
    for j,(label,pop) in enumerate(populations(seed).items()):
        unit=weighted_summary(pop['z'],pop['weights']);mc=uncertainty(pop,seed+5911+j)
        values=t.space.physical(pop['z'])*case['tau_ref_MPa'];physical=weighted_summary(values,pop['weights'])
        summaries[label]={'unit_summary':unit,'physical_MPa_summary':physical,
                'unit_MC_uncertainty':mc,'posterior_source':pop['source'],
                'physical_mean_MCSE_MPa':mc['mean_MCSE']*scales,
                'physical_quantile_MCSE_MPa':mc['quantile_MCSE']*scales,
                'physical_covariance_MCSE_MPa2':mc['covariance_MCSE']*scales[:,None]*scales[None,:]}
        for setting in case['parameter_settings']:
            name=setting['name'];free=setting['optimise']
            if free:
                k=case['parameter_names'].index(name);mean=physical['mean'][k]
                sd=np.sqrt(physical['covariance'][k,k]);q=physical['quantiles'][:,k]
                mse=mc['mean_MCSE'][k]*scales[k];qse=mc['quantile_MCSE'][:,k]*scales[k]
            else:
                mean=setting['value']*setting['display_scale'];sd=0.;q=np.full(3,mean);mse=0.;qse=np.zeros(3)
            rows.append({'material':'fcc','noise_seed':seed,'population':label,'parameter':name,
                'status':'inferred' if free else 'fixed_by_case','unit':'MPa',
                'generating_value':setting['value']*setting['display_scale'],
                'prior_lower':setting['lower']*setting['display_scale'] if free else '',
                'prior_upper':setting['upper']*setting['display_scale'] if free else '',
                'posterior_mean':mean,'posterior_SD':sd,'q025':q[0],'q50':q[1],'q975':q[2],
                'mean_MCSE':mse,'q025_MCSE':qse[0],'q50_MCSE':qse[1],'q975_MCSE':qse[2],
                'posterior_source':pop['source'],'MCSE_source':mc['definition'] if free else 'fixed coefficient, zero posterior variance'})
    csv_file(base/'posterior_physical_parameters.csv',rows)
    save_json(base/'posterior_parameter_summary.json',summaries)
    reference=summaries['native_reference'];rs=reference['unit_summary'];sd=np.sqrt(np.diag(rs['covariance']))
    for mode in ['da','mh']:
        own=summaries[mode];ss=own['unit_summary'];path=base/f'corrected_{mode}/comparison_to_reference.json'
        comparison=json.loads(path.read_text());a=own['unit_MC_uncertainty'];b=reference['unit_MC_uncertainty']
        comparison.update(mean_standardised_MCSE=np.sqrt(a['mean_MCSE']**2+b['mean_MCSE']**2)/sd,
            quantile_standardised_MCSE=np.sqrt(a['quantile_MCSE']**2+b['quantile_MCSE']**2)/sd,
            covariance_standardised_difference_MCSE=np.sqrt(a['covariance_MCSE']**2+b['covariance_MCSE']**2)/sd[:,None]/sd[None,:],
            MC_uncertainty_interpretation='Independent circular moving-block MCMC bootstrap and exponential-multiplier IS bootstrap; conditioning on the frozen proposal.',
            posterior_parameter_summary=str(base/'posterior_parameter_summary.json'))
        save_json(path,comparison)
    info=json.loads((base/'native_validation/native_conditional_information.json').read_text())
    info_rows=[]
    for record in info:
        for name,eigen in record['group_conditional_eigenvalues'].items():
            for k,value in enumerate(eigen):
                info_rows.append({'material':'fcc','noise_seed':seed,'source':'native_complete_history_finite_difference',
                    'state':record['state'],'unit_coordinate_step':record['unit_step'],'group':name,
                    'eigenvalue_index':k,'conditional_information_eigenvalue':value,
                    'coordinates':'affine prior unit coordinates; whitened with saved observation covariance'})
    q=json.loads((base/'final_GP_only_proposal/gp_proposal_summary.json').read_text())
    for name,eigen in q['conditional_eigenvalues'].items():
        for k,value in enumerate(eigen):
            info_rows.append({'material':'fcc','noise_seed':seed,'source':'frozen_GP_posterior_averaged_16_centres',
                'state':'own_GP_posterior','unit_coordinate_step':.001,'group':name,
                'eigenvalue_index':k,'conditional_information_eigenvalue':value,
                'coordinates':'affine prior unit coordinates; whitened with saved observation covariance'})
    csv_file(base/'conditional_information_audit.csv',info_rows)
    return rows,info_rows


def curves(seed, draws=256, workers=4):
    base=HERE/f'noise_{seed}';out=base/'final_predictive';out.mkdir(exist_ok=True)
    ref_target=saved_target(seed);ref_target.phase='retrospective_virtual_generating_curve_validation'
    scale=ref_target.case['tau_ref_MPa'];allrows=[];reports={}
    for population_index,(label,pop) in enumerate(populations(seed).items()):
        cache=HERE/'native_cache' if label=='native_reference' else base/f'corrected_{label}/native_cache'
        target=saved_target(seed,cache);target.phase='retrospective_native_predictive_validation'
        rng=np.random.default_rng(seed+4004+population_index*104729)
        if 'chains' in pop:
            if draws%len(pop['chains']):raise ValueError('Equal predictive draws per chain required')
            n=pop['chains'].shape[1];per=draws//len(pop['chains'])
            ids=np.concatenate([j*n+rng.integers(n,size=per) for j in range(len(pop['chains']))])
        else:ids=rng.choice(len(pop['z']),draws,p=pop['weights'])
        z=pop['z'][ids];task_reports={}
        for task in target.case['tasks']:
            if task['role']=='calibration':
                for state in z:
                    key=target.runner.cache_key(target.space.physical(state),task)
                    if not (target.runner.cache/(key+'.json')).exists():
                        raise RuntimeError('Saved posterior calibration history is absent for the current native target: '+key)
            path=out/f'{label}_{task["name"]}.npz'
            if path.exists():
                saved=np.load(path)
                if not np.array_equal(saved['unit_states'],z):raise RuntimeError('Predictive state population changed: '+str(path))
                y=saved['stress_MPa'];generating=saved['generating_MPa']
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    y=np.asarray(list(pool.map(lambda state:target.evaluate(target.space.physical(state),task)['vector'],z)))*scale
                if task['role']=='calibration':generating=target.generating_responses[target.slices[task['path']]]*scale
                else:generating=ref_target.evaluate(ref_target.case['truth'],task)['vector']*scale
                np.savez_compressed(path,unit_states=z,posterior_population_indices=ids,
                    source_population_weights_at_draws=pop['weights'][ids],stress_MPa=y,generating_MPa=generating)
            grid=np.asarray(task.get('observation_strain',np.linspace(target.case['strain_min'],target.case['strain_end'],target.case['stress_samples'])))
            mean=y.mean(axis=0);q=np.quantile(y,[.025,.5,.975],axis=0);meanse=y.std(axis=0,ddof=1)/np.sqrt(draws)
            bootstrap_rng=np.random.default_rng(seed+12281+population_index*103+len(task_reports))
            if 'chains' in pop:
                m=len(pop['chains']);per=draws//m
                meanse=np.sqrt(y.reshape(m,per,-1).var(axis=1,ddof=1).mean(axis=0)/draws)
                bootstrap_ids=np.concatenate([j*per+bootstrap_rng.integers(per,size=(256,per)) for j in range(m)],axis=1)
            else:bootstrap_ids=bootstrap_rng.integers(draws,size=(256,draws))
            boots=np.quantile(y[bootstrap_ids],[.025,.5,.975],axis=1)
            qse=boots.std(axis=1,ddof=1)
            if 'chains' not in pop:
                # E_{I~w}[w_I(f_I-mu)^2] estimates sum_i w_i^2
                # (f_i-mu)^2 without another native population evaluation.
                source_mean_variance=(len(pop['z'])/(len(pop['z'])-1)*draws/(draws-1)
                    *np.mean(pop['weights'][ids,None]*(y-mean)**2,axis=0))
                total_mean_mcse=np.sqrt(meanse**2+source_mean_variance)
                levels=np.array([.025,.5,.975])[:,None]
                indicators=(y[None,:,:]<=q[:,None,:]).astype(float)
                source_cdf_var=len(pop['z'])/(len(pop['z'])-1)*np.mean(
                    pop['weights'][ids][None,:,None]*(indicators-levels[:,None,:])**2,axis=1)
                source_qse=qse*np.sqrt(draws*source_cdf_var/(levels*(1-levels)))
                total_q_mcse=np.sqrt(qse**2+source_qse**2)
                combined_scope='IS delta-method source variance plus conditional posterior-resampling variance; quantile source variance uses the corresponding CDF delta ratio.'
            else:
                m=len(pop['chains']);per=draws//m;grouped=y.reshape(m,per,-1)
                cluster_mean_se=grouped.mean(axis=1).std(axis=0,ddof=1)/np.sqrt(m)
                leave=np.asarray([np.quantile(np.delete(grouped,j,axis=0).reshape(-1,y.shape[1]),[.025,.5,.975],axis=0) for j in range(m)])
                cluster_qse=np.sqrt((m-1)/m*np.sum((leave-leave.mean(axis=0))**2,axis=0))
                total_mean_mcse=np.maximum(meanse,cluster_mean_se)
                total_q_mcse=np.maximum(qse,cluster_qse)
                combined_scope=f'Four independent chain clusters with {per} native resamples per chain: mean cluster standard error and delete-one-chain quantile jackknife, each floored at conditional resampling MCSE. Four-cluster uncertainty estimates are approximate.'
            covariance=observation_covariance(target.case,generating/scale,task)*scale**2
            future=y+rng.multivariate_normal(np.zeros(len(mean)),covariance,size=draws)
            fq=np.quantile(future,[.025,.975],axis=0)
            observed=target.obs.values[target.slices[task['path']]]*scale if task['role']=='calibration' else np.full(len(mean),np.nan)
            for i,strain in enumerate(grid):
                allrows.append({'material':'fcc','noise_seed':seed,'population':label,'task':task['name'],'role':task['role'],
                    'equivalent_strain':strain,'generating_stress_MPa':generating[i],
                    'observed_stress_MPa':observed[i] if np.isfinite(observed[i]) else '',
                    'native_latent_mean_MPa':mean[i],'native_latent_q025_MPa':q[0,i],
                    'native_latent_q50_MPa':q[1,i],'native_latent_q975_MPa':q[2,i],
                    'predictive_resampling_mean_MCSE_MPa':meanse[i],
                    'predictive_resampling_q025_MCSE_MPa':qse[0,i],'predictive_resampling_q975_MCSE_MPa':qse[2,i],
                    'combined_posterior_and_resampling_mean_MCSE_MPa':total_mean_mcse[i],
                    'combined_q025_MCSE_MPa':total_q_mcse[0,i],'combined_q975_MCSE_MPa':total_q_mcse[2,i],
                    'future_observation_q025_MPa':fq[0,i],'future_observation_q975_MPa':fq[1,i],
                    'draws':draws,'source_population':pop['source'],'source_native_curves':str(path)})
            task_reports[task['name']]={'role':task['role'],'draws':draws,
                'mean_stress_MPa':mean,'credible_95_MPa':q[[0,2]],'mean_MCSE_MPa':meanse,
                'credible_endpoint_MCSE_MPa':qse[[0,2]],'future_observation_95_MPa':fq,
                'combined_mean_MCSE_MPa':total_mean_mcse,'combined_credible_endpoint_MCSE_MPa':total_q_mcse[[0,2]],
                'combined_predictive_MCSE_method':combined_scope,
                'mean_RMSE_to_generating_MPa':np.sqrt(np.mean((mean-generating)**2)),
                'fraction_strain_points_generating_in_credible95':np.mean((generating>=q[0])&(generating<=q[2])),
                'independent_resample_half_mean_RMSE_MPa':np.sqrt(np.mean((y[:draws//2].mean(axis=0)-y[draws//2:].mean(axis=0))**2)),
                'source_native_curves':str(path)}
        reports[label]={'tasks':task_reports,'native_cost':target.cost_snapshot(),'source_population':pop['source']}
        events=out/f'{label}_native_events.json.gz'
        if not events.exists():target.save_events(events)
    for label in ['da','mh']:
        for task in ref_target.case['tasks']:
            a=reports[label]['tasks'][task['name']];b=reports['native_reference']['tasks'][task['name']]
            difference=np.asarray(a['mean_stress_MPa'])-b['mean_stress_MPa']
            a['RMSE_mean_vs_native_reference_MPa']=np.sqrt(np.mean(difference**2))
            a['max_mean_difference_vs_reference_MPa']=np.max(np.abs(difference))
            a['combined_predictive_resampling_MCSE_MPa']=np.sqrt(np.asarray(a['mean_MCSE_MPa'])**2+np.asarray(b['mean_MCSE_MPa'])**2)
            a['combined_mean_difference_MCSE_MPa']=np.sqrt(np.asarray(a['combined_mean_MCSE_MPa'])**2+np.asarray(b['combined_mean_MCSE_MPa'])**2)
    reports['interpretation']={'latent_intervals':'Native deterministic latent stress response induced by posterior uncertainty; no added observation noise.',
        'future_intervals':'Native latent response plus a new independent correlated Gaussian observation error draw.',
        'MCSE':'Both conditional256-draw resampling MCSE and source-posterior/resampling MCSE estimates are provided. IS uses importance delta influence; MCMC uses four-chain clusters. Parameter-source MCSE is separately reported in posterior_parameter_summary.json.',
        'heldout_validation':'Prescribed virtual plane-strain history at fixed64grain texture; not experimental validation.',
        'generating_values_used_for_inference':False,'curve_native_cost_scope':'Retrospective validation, excluded from online method costs.'}
    reports['generating_curve_native_cost']=ref_target.cost_snapshot()
    if not (out/'generating_native_events.json.gz').exists():ref_target.save_events(out/'generating_native_events.json.gz')
    save_json(out/'prediction_summary.json',reports)
    csv_file(base/'native_predictive_curves.csv',allrows)
    print(seed,'native256 predictive exports',len(allrows),'rows',flush=True)
    return allrows


def grain_reference_audit():
    base=HERE/'noise_20261116';out=base/'grain128_reference'
    comparison=json.loads((out/'comparison.json').read_text());coarse=load_reference(base/'continuous_reference')
    refined=load_reference(out if (out/'reference_summary.json').exists() and json.loads((out/'reference_summary.json').read_text())['status']=='complete' else out/'adapted_final_reference')
    paired=np.array_equal(coarse['z'],refined['z']);rng=np.random.default_rng(20261116101)
    summary_c=weighted_summary(coarse['z'],coarse['weights']);summary_r=weighted_summary(refined['z'],refined['weights'])
    sd=np.sqrt(np.diag(summary_c['covariance']));ds=[];dc=[];dq=[];dz=[]
    for _ in range(256):
        multiplier=rng.exponential(size=len(coarse['z']))
        cm=coarse['weights']*multiplier;rm=refined['weights']*(multiplier if paired else rng.exponential(size=len(refined['z'])))
        cs=weighted_summary(coarse['z'],cm);rs=weighted_summary(refined['z'],rm)
        ds.append((rs['mean']-cs['mean'])/sd);dc.append((rs['covariance']-cs['covariance'])/sd[:,None]/sd[None,:])
        dq.append((rs['quantiles']-cs['quantiles'])/sd)
        dz.append(np.log(rm.sum())-np.log(cm.sum()))
    rows=[];bad=[];all_receipts=0;orphan=0
    cache=HERE/'grain128_reference_cache'
    for run in cache.iterdir():
        if not run.is_dir():continue
        rp=run/'receipt.json'
        if not rp.exists():orphan+=1;continue
        r=json.loads(rp.read_text());all_receipts+=1
        lines=(run/'texture.tex').read_text().splitlines();n=int(lines[3].split()[1]);count=len(lines)-4
        good=r['task']['grains']==128 and n==128 and count==128
        if not good:bad.append(str(run))
    if bad:raise RuntimeError('Non128 native reference receipts: '+str(bad[:5]))
    # A stopped process can leave its uncheckpointed per-call trace unavailable.
    # Reconstruct the complete evaluation provenance from saved populations and
    # verify each content address; do not invent original call clocks/cache hits.
    original=saved_target(20261116);case128=copy.deepcopy(original.case)
    for task in case128['tasks']:task['grains']=128
    a=np.load(base/'observations.npz');m=json.loads((base/'observation_manifest.json').read_text())
    target128=NativeTarget(case128,EXE,cache,observations={'values':a['values'],'covariance':a['covariance'],'slices':m['slices']})
    provenance=[]
    def add(states,target,tasks,phase):
        for state in states:
            if not target.space.valid(state):continue
            theta=target.space.physical(state)
            for task in tasks:
                key=target.runner.cache_key(theta,task);path=target.runner.cache/(key+'.json')
                if not path.exists():raise RuntimeError('Missing grain-reference provenance '+str(path))
                r=json.loads(path.read_text())
                provenance.append({'phase':phase,'unit_state':state.tolist(),'theta':theta.tolist(),'task':task,
                    'cache_key':key,'receipt_path':str(path),'run_dir':r['run_dir'],
                    'creation_native_CPU_seconds_including_retries':r['creation_cost_seconds']})
    add(refined['z'],target128,target128.tasks,'grain128_frozen_final_reference')
    for folder,label,target in [(out,'grains64',original),(out,'grains128',target128)]:
        pred=np.load(folder/f'{label}_heldout_predictions.npz')
        add(pred['unit_states'],target,[next(t for t in target.case['tasks'] if t['role']=='prediction')],label+'_heldout_reference_validation')
    with gzip.open(out/'reconstructed_complete_native_requests.json.gz','wt') as f:json.dump(json_safe(provenance),f)
    validation_keys={}
    for row in provenance:validation_keys.setdefault(row['cache_key'],row['creation_native_CPU_seconds_including_retries'])
    arrays128=np.load(out/'observations.npz')
    observations_equal=bool(np.array_equal(a['values'],arrays128['values']) and np.array_equal(a['covariance'],arrays128['covariance']))
    if not observations_equal:raise RuntimeError('Grain128 used different observations')
    curves64=np.load(out/'grains64_heldout_predictions.npz')['stress_MPa']
    curves128=np.load(out/'grains128_heldout_predictions.npz')['stress_MPa']
    delta=curves128-curves64;delta_mean=delta.mean(axis=0)
    predictive_boot=delta[rng.integers(len(delta),size=(256,len(delta)))].mean(axis=1)
    audit={'same_saved_observations_and_covariance':observations_equal,'paired_frozen_proposal_draws':paired,
        'mean_shift_baseline_SD':comparison['mean_shift_in_baseline_SD'],
        'mean_shift_baseline_SD_MCSE':np.std(ds,axis=0,ddof=1),
        'quantile_shift_baseline_SD':comparison['quantile_shift_in_baseline_SD'],
        'quantile_shift_baseline_SD_MCSE':np.std(dq,axis=0,ddof=1),
        'covariance_difference_baseline_SD_units':comparison['covariance_standardised_difference'],
        'covariance_difference_MCSE':np.std(dc,axis=0,ddof=1),
        'covariance_standardised_Frobenius_difference':np.linalg.norm(comparison['covariance_standardised_difference']),
        'covariance_standardised_Frobenius_difference_MCSE':np.linalg.norm(np.asarray(dc),axis=(1,2)).std(ddof=1),
        'max_abs_quantile_shift_baseline_SD':np.max(np.abs(comparison['quantile_shift_in_baseline_SD'])),
        'max_abs_quantile_shift_baseline_SD_MCSE':np.max(np.abs(np.asarray(dq)),axis=(1,2)).std(ddof=1),
        'logZ_change':comparison['logZ_change'],'logZ_change_MCSE':np.std(dz,ddof=1),
        'uncertainty_method':'256 paired exponential-multiplier IS bootstraps of known-proposal draws; conditioning on frozen proposals',
        'native_receipts_audited':all_receipts,'native128task_and_texture_B128_and128rows':not bad,
        'orphan_run_directories_retained':orphan,'refined_ESS':refined['summary']['ess'],
        'complete_reference_and_predictive_provenance':str(out/'reconstructed_complete_native_requests.json.gz'),
        'reconstructed_provenance_histories':len(provenance),
        'unique_required_reference_and_heldout_validation_native_histories':len(validation_keys),
        'unique_required_reference_and_heldout_validation_native_CPU_seconds':sum(validation_keys.values()),
        'validation_cost_scope':'Complete cold native dependency union from frozen populations and heldout resamples, including retries. Current-process timing snapshots alone can omit loaded reference checkpoints. This validation is not a64-grain method dependency.',
        'provenance_limit':'Reconstructed from saved populations and native receipts; not original uncheckpointed per-call timings or cache-hit telemetry.',
        'reference128_used_by64_algorithm':False,'refined_reference_population':str(out/'reference_population.npz'),
        'heldout_mean_shift_RMSE_MPa':comparison['heldout_mean_shift_RMSE_MPa'],
        'heldout_mean_shift_max_MPa':comparison['heldout_mean_shift_max_MPa'],
        'heldout_mean_shift_MPa':delta_mean,
        'heldout_mean_shift_MCSE_MPa':delta.std(axis=0,ddof=1)/np.sqrt(len(delta)),
        'heldout_mean_shift_RMSE_MCSE_MPa':np.sqrt(np.mean(predictive_boot**2,axis=1)).std(ddof=1),
        'heldout_mean_shift_max_MCSE_MPa':np.max(np.abs(predictive_boot),axis=1).std(ddof=1),
        'heldout_predictive_MCSE_scope':'Conditional on the source IS populations;128 paired common-random-number weighted posterior resamples. Source posterior IS uncertainty is separately reported.',
        'interpretation':'Finite aggregate sensitivity under identical64grain-generated virtual observations; not orientation convergence or experimental validation.'}
    save_json(out/'uncertainty_and_native128_audit.json',audit)
    return audit


def run():
    parameters=[];information=[];predictive=[]
    for seed in [20261116,20261117]:
        p,i=coefficients(seed);parameters.extend(p);information.extend(i)
        predictive.extend(curves(seed))
    csv_file(HERE/'posterior_physical_parameters.csv',parameters)
    csv_file(HERE/'conditional_information_audit.csv',information)
    csv_file(HERE/'native_predictive_curves.csv',predictive)
    grain_reference_audit()
    save_json(HERE/'scientific_export_manifest.json',{'status':'complete','parameter_rows':len(parameters),
        'curve_rows':len(predictive),'conditional_information_rows':len(information),
        'native_draws_per_population_and_task':256,'noise_seeds':[20261116,20261117],
        'population_labels':['native_reference','da','mh'],'tasks':['tension_x','shear_xy','plane_strain'],
        'physical_coefficients':'All three inferred Voce coefficients plus fixed theta1; dimensional MPa scaling20.',
        'sources':{str(p):digest_file(p) for p in [HERE/'posterior_physical_parameters.csv',HERE/'native_predictive_curves.csv',HERE/'conditional_information_audit.csv',Path(__file__)]}})
    print('FCC scientific exports complete',flush=True)


if __name__=='__main__':run()
