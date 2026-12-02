#!/usr/bin/env python3
"""Qualify final GP-only FCC methods and audit their full native dependency union.

The historical native-pilot approaches remain development work. Both retained
methods pay for exactly the same active training and frozen GP proposal build.
All physical attempts, including failed and interrupted runs, remain recorded
in the separate study-wide ledger.
"""
from run_fcc import *
from export_final_science import csv_file
import gzip
import re
import csv


def read_requests(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def phase_manifest():
    deployments=[]
    for seed in [20261116,20261117]:
        base=HERE/f'noise_{seed}';training=base/'design_17/conditional';proposal=base/'final_GP_only_proposal'
        for mode in ['da','mh']:
            sampler=base/f'corrected_{mode}'
            required=[{'stage':'complete_history_pilot_and_active_training',
                'trace':str(training/'reconstructed_native_requests.json.gz'),
                'summary':str(training/'training_summary.json'),'phase_filter':None,
                'native_cache':str(HERE/'native_cache'),
                'provenance':'Saved pilot/acquisition coordinates checked against native content-addressed receipts.'},
                {'stage':'frozen_GP_only_proposal_construction_and_required_GP_validation',
                 'trace':None,'summary':str(proposal/'gp_proposal_summary.json'),
                 'native_calls':0,'phase_filter':None,
                 'provenance':'Own frozen GP arrays, saved observations/covariance and prior. All GP proposal validation is included in construction CPU.'},
                {'stage':'retained_original_target_sampling_including_burn',
                 'trace':str(sampler/'native_requests.json.gz'),
                 'summary':str(sampler/'sampling_summary.json'),'phase_filter':'corrected_sampling_'+mode,
                 'native_cache':str(sampler/'native_cache'),
                 'provenance':'Distinct fresh cache per method/noise; complete original-likelihood histories and every numerical retry are retained.'}]
            deployments.append({'material':'fcc','noise_seed':seed,'method':mode,
                'method_label':'two-stage original-corrected DA' if mode=='da' else 'direct original-likelihood MH with same learned proposal',
                'required_cold_stages':required,'optional_shared_diagnostic_GP_training':[],
                'same_training_GP_q_RW_covariance_and_GP_information_for_both_methods':True,
                'saved_observation_dependency':str(base/'observations.npz'),
                'final_protocol':str(sampler/'final_protocol_dependencies.json'),
                'deduplicate_key':'native history cache_key across all actually required stages',
                'excluded_scopes':['synthetic observation generation','independent continuous reference',
                    'grain128 reference and predictive robustness','all retrospective curve/refinement/texture/information validation',
                    'all abandoned native LS/adaptive/independence-only proposal trials and their cache replays',
                    'other learning controls or design replicates'],
                'physical_attempt_inventory':str(HERE/'global_native_attempt_inventory.json.gz')})
    manifest={'status':'final_GP_only_protocol','deployments':deployments,
        'cost_policy':'Unique required native history content addresses are charged once over the final dependency union, using retry-inclusive measured creation native CPU. Both methods include the same training and GP-only q build/validation. Study-wide physical attempts are a separate ledger.',
        'wall_time_policy':'Observed shared-machine wall time is reported and is not an exclusive hardware benchmark.',
        'Python_timer_scope':'Measured operation timers include GP/acquisition, q construction and required q validation, sampler execution/diagnostics/native-output handling, and final sampler dependency loading. Interpreter/module-import startup before those timers is not measured.',
        'development_provenance':'Earlier native-pilot reports are retained under history/pre_GP_only_final_reporting and the noise-specific history directories.',
        'source':str(Path(__file__).resolve())}
    save_json(HERE/'deployment_stage_trace_manifest.json',manifest)
    return manifest


def required_union(deployment):
    seen={};stages=[];duplicates=0
    for stage in deployment['required_cold_stages']:
        additions=[];phase=stage.get('phase_filter');trace=stage.get('trace')
        if trace is None:
            stages.append({'stage':stage['stage'],'unique_additional_histories':0,'unique_additional_native_CPU_seconds':0.,'trace':None})
            continue
        for request in read_requests(trace):
            if phase is not None and request.get('phase')!=phase:continue
            if request.get('success',True) is False:raise RuntimeError('Unresolved final method native request')
            key=request['cache_key']
            if key in seen:duplicates+=1;continue
            index=Path(stage['native_cache'])/(key+'.json')
            if not index.exists():raise RuntimeError('Missing final native receipt '+str(index))
            receipt=json.loads(index.read_text())
            if not receipt['success']:raise RuntimeError('Unsuccessful canonical final receipt '+str(index))
            if not receipt.get('creation_cpu_time_measured',receipt.get('cpu_time_measured',False)):
                raise RuntimeError('Native CPU not measured for '+str(index))
            seen[key]={'cache_key':key,'first_required_stage':stage['stage'],'receipt_path':str(index),
                'run_dir':receipt['run_dir'],'creation_native_CPU_seconds_including_retries':receipt['creation_cost_seconds'],
                'previous_attempt_receipts':receipt.get('previous_attempt_receipts',[])}
            additions.append(key)
        stages.append({'stage':stage['stage'],'unique_additional_histories':len(additions),
                'unique_additional_native_CPU_seconds':sum(seen[k]['creation_native_CPU_seconds_including_retries'] for k in additions),'trace':trace})
    base=HERE/f'noise_{deployment["noise_seed"]}'/f'corrected_{deployment["method"]}'
    with gzip.open(base/'required_native_dependency_union.json.gz','wt') as f:json.dump(list(seen.values()),f)
    summary={'material':'fcc','noise_seed':deployment['noise_seed'],'method':deployment['method'],
        'unique_required_histories':len(seen),'unique_required_native_CPU_seconds':sum(v['creation_native_CPU_seconds_including_retries'] for v in seen.values()),
        'duplicate_request_keys_not_double_charged':duplicates,'stages':stages,
        'dependency_union':str(base/'required_native_dependency_union.json.gz'),
        'policy':'Deduplicate only the actual final AL+GP-only q+retained sampler dependency union; charge numerical retries through each required history creation receipt. Abandoned native proposals are development work.'}
    save_json(base/'unique_deployment_native_cost.json',summary)
    return summary,set(seen)


def cache_directories():
    paths=[HERE/name for name in ['native_cache','validation_cache','warmup_verification_cache','grain128_reference_cache']]
    paths.extend(HERE.glob('noise_*/corrected_*/native_cache'))
    return sorted(set(p for p in paths if p.exists()))


def receipt_inventory(required_keys):
    rows=[];known=0.;unknown=0;orphan=0;by_cache={}
    for cache in cache_directories():
        count=0;cache_cpu=0.
        for run in cache.iterdir():
            if not run.is_dir():continue
            rp=run/'receipt.json'
            if rp.exists():
                r=json.loads(rp.read_text());cpu=r.get('cpu_seconds');key=r['cache_key']
                row={'cache':str(cache),'run_dir':str(run),'receipt':str(rp),'status':'success' if r['success'] else 'failed',
                    'cache_key':key,'task':r['task'],'parameters':r['parameters'],'attempt':r['numerical_attempt'],
                    'cpu_seconds':cpu,'cost_seconds':r.get('cost_seconds'),'wall_seconds':r.get('wall_seconds'),
                    'executable_sha256':r['executable_sha256'],'input_sha256':r['input_sha256'],
                    'matches_any_final_required_history_key':key in required_keys,
                    'compressed_outputs_manifest':str(run/'raw_output_compression.json') if (run/'raw_output_compression.json').exists() else None}
            else:
                orphan+=1;stderr=run/'stderr.log';log=stderr.read_text(errors='replace') if stderr.exists() else ''
                if not log and (run/'stderr.log.gz').exists():
                    with gzip.open(run/'stderr.log.gz','rt') as f:log=f.read()
                parts=[re.search(rf'(?m)^{kind}\s+([0-9.]+)\s*$',log) for kind in ['user','sys']]
                cpu=sum(float(p.group(1)) for p in parts) if all(parts) else None
                row={'cache':str(cache),'run_dir':str(run),'status':'interrupted_orphan_without_receipt','cpu_seconds':cpu,
                    'retained_files':sorted(p.name for p in run.iterdir()),'cost_seconds':cpu,
                    'matches_any_final_required_history_key':None}
            if cpu is None:unknown+=1
            else:known+=cpu;cache_cpu+=cpu
            count+=1;rows.append(row)
        by_cache[str(cache)]={'physical_attempts':count,'known_physical_native_CPU_seconds':cache_cpu}
    with gzip.open(HERE/'global_native_attempt_inventory.json.gz','wt') as f:json.dump(json_safe(rows),f)
    summary={'attempts':len(rows),'successful':sum(r['status']=='success' for r in rows),
        'failed_with_receipt':sum(r['status']=='failed' for r in rows),'interrupted_orphan_attempts':orphan,
        'known_physical_native_CPU_seconds':known,'attempts_without_CPU_measurement':unknown,
        'physical_CPU_total_complete':unknown==0,'by_cache':by_cache,
        'cost_interpretation':'Count each physical run directory once with per-attempt cpu_seconds. Includes all development, discarded, reference, control and validation attempts and fresh final method caches. Unknown interrupted CPU is not invented. This ledger is distinct from the unique required cold method dependency cost.',
        'attempt_inventory':str(HERE/'global_native_attempt_inventory.json.gz')}
    save_json(HERE/'global_native_attempt_summary.json',summary)
    return summary


def development_ledger():
    rows=[]
    for seed in [20261116,20261117]:
        base=HERE/f'noise_{seed}'
        for folder in ['deployment_warmup','deployment_adaptive_warmup','warmup_cost_verification']:
            p=base/folder
            rows.append({'noise_seed':seed,'stage':folder,'scope':'development_or_retrospective_verification_not_final_dependency',
                'path':str(p),'source_summaries':[str(q) for q in p.glob('*.json')]})
        for p in (base/'history').iterdir() if (base/'history').exists() else []:
            if not p.is_dir():continue
            summaries=[]
            for name in ['sampling_summary.json','charged_tuning.json','development_cost.json']:
                f=p/name
                if f.exists():
                    a=json.loads(f.read_text());s={'source':str(f)}
                    for key in ['completed_native_CPU_actual','completed_python_CPU','partial_after_checkpoint_native_CPU',
                                'completed_attempt_cold_native_CPU_seconds','completed_attempt_python_CPU_seconds',
                                'completed_replay_actual_native_CPU_seconds','completed_replay_python_CPU_seconds',
                                'partial_after_checkpoint_native_CPU_seconds','python_cpu_seconds','wall_seconds','cost']:
                        if key in a:s[key]=a[key]
                    summaries.append(s)
            rows.append({'noise_seed':seed,'stage':p.name,'scope':'abandoned_method_development_not_final_dependency',
                'path':str(p),'source_summaries':summaries})
    save_json(HERE/'study_development_phase_ledger.json',{'entries':rows,
        'policy':'All physical native attempts occur in global_native_attempt_inventory.json.gz. The phase summaries preserve measured Python and native costs; overlapping replay totals are not added as physical costs.',
        'uncheckpointed_interrupted_python_CPU':'Unavailable; retained as an explicit measurement limit.'})


def study_phase_traces():
    regions=[HERE]
    for seed in [20261116,20261117]:
        base=HERE/f'noise_{seed}'
        regions.extend(base/name for name in ['continuous_reference','deployment_warmup','warmup_cost_verification',
            'deployment_adaptive_warmup','native_validation','heldout_prediction','final_predictive','corrected_da','corrected_mh',
            'grain128_reference','grain128_reference/own_reference_adaptation','grain128_reference/adapted_final_reference'])
        regions.extend(base.glob('design_*/*'))
        if (base/'history').exists():regions.extend((base/'history').iterdir())
    entries=[]
    for region in sorted(set(p for p in regions if p.is_dir())):
        traces=[p for p in region.glob('*.json.gz') if 'requests' in p.name or 'events' in p.name]
        if not traces:continue
        row={'phase_directory':str(region),'traces':[]}
        for path in traces:
            with gzip.open(path,'rt') as f:data=json.load(f)
            row['traces'].append({'path':str(path),'records':len(data),
                'kind':'reconstructed_evaluation_provenance' if 'reconstruct' in path.name else 'saved_process_call_or_runner_event_trace',
                'sha256':digest_file(path)})
        summary=region/'sampling_summary.json'
        if summary.exists():
            a=json.loads(summary.read_text());row['retained_chain_qualified']=a['diagnostics']['converged']
            row['steps_per_chain']=a['steps_per_chain'];row['sampling_summary']=str(summary)
        entries.append(row)
    save_json(HERE/'study_phase_trace_manifest.json',{'phases':entries,
        'global_physical_attempts':str(HERE/'global_native_attempt_inventory.json.gz'),
        'limits':'Each original trace covers its saved process/checkpoint. Explicit reconstructed populations provide complete evaluation provenance when stopped processes lost uncheckpointed call clocks; reconstructed traces do not invent cache-hit telemetry. All orphan run directories remain in the physical attempt inventory.'})


def validation_native_audit():
    records=[];counts={};orphans=[]
    for run in (HERE/'validation_cache').iterdir():
        if not run.is_dir():continue
        path=run/'receipt.json'
        if not path.exists():orphans.append(str(run));continue
        r=json.loads(path.read_text());lines=(run/'texture.tex').read_text().splitlines()
        n=int(lines[3].split()[1]);increments=int(r['observation_map']['actual_increment_count'])
        if n!=r['task']['grains'] or len(lines)-4!=n or increments not in [60,120]:
            raise RuntimeError('Validation input/receipt does not match refinement specification: '+str(run))
        key=(n,increments,r['task']['texture_seed'],r['success']);counts[key]=counts.get(key,0)+1
        records.append({'receipt':str(path),'input_grains':n,'actual_increments':increments,
            'task':r['task'],'success':r['success'],'native_complete_history_parser_succeeded':r['success']})
    report={'status':'complete','all_leaf_inputs_match_task_grains_and_native_increment_maps':True,
        'receipts':len(records),'orphan_run_directories_retained':orphans,
        'counts':[{'grains':k[0],'actual_increments':k[1],'texture_seed':k[2],'success':k[3],'receipts':v} for k,v in sorted(counts.items())],
        'leaves':records,'source':str(Path(__file__).resolve())}
    save_json(HERE/'validation_native_receipt_audit.json',report)
    return report


def learning_design_audit():
    case=config()['case'];space=parameter_space(case);tasks=[t for t in case['tasks'] if t['role']=='calibration'];records=[]
    for seed in [20261116,20261117]:
        base=HERE/f'noise_{seed}'
        for design in [17,29,43,61,89]:
            paired={task['name']:dict(np.load(base/f'design_{design}/conditional/query_00_{task["name"]}_gp.npz')) for task in tasks}
            for strategy in ['conditional','density','joint','space_filling']:
                out=base/f'design_{design}'/strategy;queries=json.loads((out/'acquisition.json').read_text())
                if len(queries)!=12:raise RuntimeError('Active history budget changed')
                for task in tasks:
                    pilot=np.load(out/f'query_00_{task["name"]}_gp.npz');final=np.load(out/f'query_12_{task["name"]}_gp.npz')
                    if not (np.array_equal(pilot['x'],paired[task['name']]['x']) and np.array_equal(pilot['y'],paired[task['name']]['y'])):
                        raise RuntimeError('Learning controls do not share paired pilot inputs/responses')
                    extra=[q['z'] for q in queries if q['task']==task['name']]
                    expected=np.vstack([pilot['x'],np.asarray(extra).reshape(-1,3)])
                    if len(pilot['x'])!=16 or not np.array_equal(final['x'],expected):raise RuntimeError('Frozen GP training coordinates do not match complete-history queries')
                latin=None
                if strategy=='space_filling':
                    expected=budget_latin_hypercube(space,12,design);actual=np.asarray([q['z'] for q in queries])
                    if not np.array_equal(expected,actual):raise RuntimeError('Budget LHS control is not the prescribed12-point design')
                    if [q['task'] for q in queries]!=[tasks[j%len(tasks)]['name'] for j in range(12)]:raise RuntimeError('Budget LHS task allocation changed')
                    latin=all(len(np.unique(np.floor(actual[:,j]*12).astype(int)))==12 for j in range(3))
                    if not latin:raise RuntimeError('Budget design does not satisfy Latin marginal strata')
                records.append({'noise_seed':seed,'design_seed':design,'strategy':strategy,'pilot_per_task':16,
                    'additional_complete_histories':12,'paired_pilot_inputs_and_responses_equal':True,
                    'final_GP_coordinates_equal_pilot_plus_saved_queries':True,'budget_LHS12_all_marginal_strata':latin})
    report={'status':'complete','controls':len(records),'records':records,
        'paired_designs_per_noise':5,'noise_replicates':2,'source':str(Path(__file__).resolve())}
    save_json(HERE/'learning_design_and_budget_audit.json',report)
    return report


def run():
    manifest=phase_manifest();rows=[];all_keys=set();results={}
    data16=np.load(HERE/'noise_20261116/observations.npz');data17=np.load(HERE/'noise_20261117/observations.npz')
    if not (np.array_equal(data16['generating_responses'],data17['generating_responses'])
        and np.array_equal(data16['covariance'],data17['covariance'])
        and not np.array_equal(data16['values'],data17['values'])):
        raise RuntimeError('Noise-replicate datasets do not share the prescribed generating response/covariance with distinct noise')
    with (HERE/'learning_metrics.csv').open(newline='') as f:learning_rows=list(csv.DictReader(f))
    grid={(int(r['noise_seed']),int(r['design_seed']),r['strategy'],int(r['additional_histories'])) for r in learning_rows}
    expected={(seed,design,strategy,epoch) for seed in [20261116,20261117] for design in [17,29,43,61,89]
        for strategy in ['conditional','density','joint','space_filling'] for epoch in range(13)}
    if len(learning_rows)!=520 or grid!=expected:raise RuntimeError('Learning trajectory grid is incomplete or duplicated')
    if not all(r['KL_reliable']=='True' and r['native_posterior_centered_log_error_risk_reliable']=='True' for r in learning_rows):
        raise RuntimeError('Unreliable learning trajectory entry')
    for deployment in manifest['deployments']:
        seed=deployment['noise_seed'];mode=deployment['method'];base=HERE/f'noise_{seed}'
        sample=json.loads((base/f'corrected_{mode}/sampling_summary.json').read_text())
        d=sample['diagnostics']
        if not d['converged'] or not(d['rhat_max']<1.01 and d['ess_min']>=400):raise RuntimeError('Final sampler not qualified')
        protocol=json.loads((base/f'corrected_{mode}/final_protocol_dependencies.json').read_text())
        q=json.loads((base/'final_GP_only_proposal/gp_proposal_summary.json').read_text())
        training=json.loads((base/'design_17/conditional/training_summary.json').read_text())
        if q['native_calls']!=0 or q['reference_arrays_or_native_warmup_used']:raise RuntimeError('Final q is not GP-only')
        if protocol['proposal_summary_sha256']!=digest_file(base/'final_GP_only_proposal/gp_proposal_summary.json'):raise RuntimeError('q changed after sampler deployment')
        if not np.array_equal(np.asarray(sample['rw_covariance']),np.asarray(q['rw_covariance'])):raise RuntimeError('Sampler RW differs from common GP kernel')
        if sample['independence_probability']!=q['independence_probability'] or sample['independence_probability']!=.5:
            raise RuntimeError('Sampler component probability differs from common GP kernel')
        for name,information in q['conditional_information'].items():
            if not np.array_equal(np.asarray(d['mechanism_summary_definition'][name]['information']),np.asarray(information)):
                raise RuntimeError('Method mechanism diagnostics differ from the frozen common GP information')
        if not protocol['GP_training_and_proposal_build_charged_to_both_methods']:raise RuntimeError('Unequal training cost')
        requests=read_requests(base/f'corrected_{mode}/native_requests.json.gz')
        expected_cache=(base/f'corrected_{mode}/native_cache').resolve()
        cache_prefix=str(expected_cache)+os.sep
        clean=all(r['phase']=='corrected_sampling_'+mode and r['task']['role']=='calibration'
            and r['task']['grains']==64 and str(r.get('run_dir','')).startswith(cache_prefix) for r in requests)
        if not clean:raise RuntimeError('Final sampler read outside its own native cache or generated observations')
        observations=np.load(base/'observations.npz')
        target_audit={'noise_seed':seed,'method':mode,'native_request_count':len(requests),
            'request_phases':sorted(set(r['phase'] for r in requests)),
            'all_native_requests_are64grain_calibration_inside_distinct_mode_cache':clean,
            'requests_reporting_existing_native_cache_at_request':sum(r['cache_existed_at_request'] for r in requests),
            'observation_generation_native_requests':sum(r['phase']=='observation_generation' for r in requests),
            'saved_observed_values_sha256':hashlib.sha256(observations['values'].tobytes()).hexdigest(),
            'saved_covariance_sha256':hashlib.sha256(observations['covariance'].tobytes()).hexdigest(),
            'saved_GP_q_summary_sha256':protocol['proposal_summary_sha256'],
            'source_sampler':str(HERE/'run_final_protocol.py'),
            'audit_hash_timing':'Retrospective hashes of saved dependencies; original q summary hash was recorded before sampling.'}
        save_json(base/f'corrected_{mode}/retained_target_and_cache_audit.json',target_audit)
        native,keys=required_union(deployment);all_keys.update(keys)
        python=training['python_cpu_seconds']+q['python_cpu_seconds']+sample['python_cpu_seconds']+protocol['loading_python_CPU_seconds']
        total=native['unique_required_native_CPU_seconds']+python
        sampler_native=next(s['unique_additional_native_CPU_seconds'] for s in native['stages'] if s['stage']=='retained_original_target_sampling_including_burn')
        row={'material':'fcc','noise_seed':seed,'method':mode,'method_label':deployment['method_label'],
            'steps_per_chain':sample['steps_per_chain'],'burn_per_chain':sample['burn_per_chain'],
            'max_Rhat':d['rhat_max'],'min_bulk_tail_mechanism_ESS':d['ess_min'],
            'unique_required_histories':native['unique_required_histories'],
            'unique_required_native_CPU_seconds':native['unique_required_native_CPU_seconds'],
            'sampler_unique_additional_native_CPU_seconds':sampler_native,
            'sampler_native_cold_CPU_seconds':sample['cost']['native_cost_seconds_cold'],
            'sampler_actual_native_CPU_seconds':sample['cost']['native_cost_seconds_actual'],
            'sampler_python_CPU_seconds':sample['python_cpu_seconds'],
            'shared_training_python_CPU_seconds':training['python_cpu_seconds'],
            'shared_GP_q_build_and_required_validation_python_CPU_seconds':q['python_cpu_seconds'],
            'loading_python_CPU_seconds':protocol['loading_python_CPU_seconds'],
            'observed_algorithm_python_CPU_seconds':python,
            'fully_inclusive_CPU_seconds':total,'deployment_total_CPU_seconds':total,
            'min_ESS_per_required_native_CPU_second':d['ess_min']/native['unique_required_native_CPU_seconds'],
            'min_ESS_per_fully_inclusive_CPU_second':d['ess_min']/total,
            'actual_wall_seconds_shared_machine':sample['wall_seconds'],
            'training_charged_to_both_methods':True,'native_pilot_development_charged_to_final_method':False,
            'source':str(base/f'corrected_{mode}/sampling_summary.json')}
        rows.append(row)
        results.setdefault(str(seed),{'sampling_costs':{}})['sampling_costs'][mode]=row
    csv_file(HERE/'sampling_cost_comparison.csv',rows)
    inventory=receipt_inventory(all_keys);development_ledger();study_phase_traces();validation_native_audit();learning_design_audit()
    learning=[]
    for seed in [20261116,20261117]:
        base=HERE/f'noise_{seed}';ref=json.loads((base/'continuous_reference/reference_summary.json').read_text())
        if ref['status']!='complete' or ref['ess']<400:raise RuntimeError('Unqualified independent reference')
        training=list(base.glob('design_*/*/training_summary.json'))
        if len(training)!=20:raise RuntimeError('Missing learning controls')
        for path in training:
            r=json.loads(path.read_text())
            if not r['metrics']['KL_reliable'] or not r['metrics']['native_posterior_centered_log_error_risk_reliable']:raise RuntimeError('Unreliable final learning metrics')
            learning.append(r)
        strategies={}
        for strategy in ['conditional','density','joint','space_filling']:
            runs=[json.loads(p.read_text()) for p in base.glob(f'design_*/{strategy}/training_summary.json')]
            strategies[strategy]={'design_seeds':sorted(r['seed'] for r in runs),
                'KL_native_to_GPmean_median':np.median([r['metrics']['KL_native_to_GPmean'] for r in runs]),
                'native_centered_log_error_risk_median':np.median([r['metrics']['native_posterior_centered_log_error_risk'] for r in runs]),
                'max_mean_bias_SD_mean':np.mean([r['metrics']['max_abs_mean_standardised'] for r in runs])}
        results[str(seed)].update(reference=ref,strategies=strategies,
            reference_cost_record_scope='Retrospective validation. Current-process reference snapshots may omit loaded checkpoints; batch creation receipts, reconstructed populations and the full physical study ledger preserve all native work.',
            native_predictive_summary=str(base/'final_predictive/prediction_summary.json'),
            physical_coefficients=str(base/'posterior_physical_parameters.csv'),
            conditional_information=str(base/'conditional_information_audit.csv'),
            refinement_checks=str(base/'native_validation/refinement_and_texture_checks.json'))
    combined={}
    for strategy in ['conditional','density','joint','space_filling']:
        runs=[r for r in learning if r['strategy']==strategy]
        combined[strategy]={'runs':len(runs),'KL_native_to_GPmean_median':np.median([r['metrics']['KL_native_to_GPmean'] for r in runs]),
            'KL_GPmean_to_native_median':np.median([r['metrics']['KL_GPmean_to_native'] for r in runs]),
            'native_centered_log_error_risk_median':np.median([r['metrics']['native_posterior_centered_log_error_risk'] for r in runs]),
            'max_mean_bias_SD_mean':np.mean([r['metrics']['max_abs_mean_standardised'] for r in runs])}
    exports=json.loads((HERE/'scientific_export_manifest.json').read_text())
    if exports['status']!='complete' or exports['native_draws_per_population_and_task']<256:raise RuntimeError('Scientific exports missing')
    grain=json.loads((HERE/'noise_20261116/grain128_reference/uncertainty_and_native128_audit.json').read_text())
    if not grain['native128task_and_texture_B128_and128rows']:raise RuntimeError('Grain128 integrity audit failed')
    report={'status':'complete','material':'FCC3','scientific_checks':{
        'continuous_native_reference_two_noise_replicates':True,
        'noise_replicates_same_generating_responses_covariance_distinct_observed_values':True,
        'paired_five_design_seeds_four_controls_520_learning_rows':True,
        'paired_pilot_responses_and_exact_budget_LHS12_strata_audited':True,
        'both_KL_directions_and_native_measure_log_error_risk_with_MCSE':True,
        'four_original_target_samplers_coordinate_and_mechanism_qualification':True,
        'distinct_fresh_native_cache_per_final_sampler_saved_observations':True,
        'same_GP_only_q_and_RW_covariance_and_GP_information_both_methods':True,
        'GP_training_q_construction_and_required_q_validation_charged_both_methods':True,
        'truth_reference_or_native_warmup_used_by_final_proposal':False,
        'native_calibration_and_heldout_latent95_curves256draws':True,
        'all_three_inferred_and_one_fixed_dimensional_Voce_coefficients':True,
        'native_increment120_grains128_256_texture_checks_and_conditional_information':True,
        'same_observation_grain128_continuous_posterior_with_MCSE_and_leaf_audit':True},
        'case':config()['case'],'results':results,'combined_learning_controls':combined,
        'grain128_robustness':grain,'physical_attempt_ledger':inventory,
        'limitations':['Prescribed virtual data and a finite orientation aggregate; no experimental validation.',
            '64 grains do not establish orientation convergence:128/256 forward differences can match or exceed sigma_error3.2MPa; same-data128 posterior/predictive shifts are reported.',
            'Two noise replicates share prescribed generating histories. Five paired design seeds per noise are not ten independent datasets.',
            'Corrected sampling efficiency is evaluated for conditional design17 per noise, with a common learned proposal baseline.',
            'No uniform conditional-control superiority is established: density and joint controls can have comparable or lower final error.',
            'Early FCC per-query Python clocks were not saved. Learning trajectories label measured no-native decision replays; original final Python totals remain separately available.',
            'Curve MCSE includes conditional256-draw resampling estimates and approximate source-posterior estimates. Four-chain cluster estimates have only four clusters; IS quantile estimates use a CDF delta approximation.',
            'Wall clocks were observed on a shared machine. Native CPU and fully inclusive CPU are reported; unknown interrupted study CPU is explicit.'],
        'source_paths':{'learning_metrics':str(HERE/'learning_metrics.csv'),
            'sampling_costs':str(HERE/'sampling_cost_comparison.csv'),
            'physical_coefficients':str(HERE/'posterior_physical_parameters.csv'),
            'native_predictive_curves':str(HERE/'native_predictive_curves.csv'),
            'conditional_information':str(HERE/'conditional_information_audit.csv'),
            'deployment_manifest':str(HERE/'deployment_stage_trace_manifest.json'),
            'scientific_export_manifest':str(HERE/'scientific_export_manifest.json'),
            'study_development_ledger':str(HERE/'study_development_phase_ledger.json'),
            'study_phase_traces':str(HERE/'study_phase_trace_manifest.json'),
            'native_refinement_receipt_audit':str(HERE/'validation_native_receipt_audit.json'),
            'paired_learning_budget_audit':str(HERE/'learning_design_and_budget_audit.json'),
            'case_driver':str(HERE/'run_final_protocol.py'),'common_utilities':str(COMMON/'production_common.py')},
        'sources_sha256':{str(p):digest_file(p) for p in [*HERE.glob('*.py'),COMMON/'production_common.py',
            HERE/'learning_metrics.csv',HERE/'sampling_cost_comparison.csv',HERE/'posterior_physical_parameters.csv',
            HERE/'native_predictive_curves.csv',HERE/'conditional_information_audit.csv',HERE/'deployment_stage_trace_manifest.json',
            HERE/'scientific_export_manifest.json',HERE/'study_phase_trace_manifest.json']}}
    save_json(HERE/'completion_report.json',report)
    print('FCC final GP-only production complete; native/cost/scientific audits passed',flush=True)


if __name__=='__main__':run()
