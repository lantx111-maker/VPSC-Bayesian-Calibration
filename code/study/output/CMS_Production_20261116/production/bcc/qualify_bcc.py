"""Expand frozen validation populations and retrospectively score fixed designs."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
from bcc_case import HERE
from run_bcc import target_for,load_reference,load_problem,qualified_metrics
from production_common import importance_reference,save_json
from postprocess_bcc import physical_summary,export_figures


def reconstruct_legacy_creation_costs(target,directory):
    """First running interpreter predates per-batch creation-cost records.

    Its immutable native receipts and original summary establish all frozen
    calls were actual new histories; recover that measured CPU, not a proxy.
    """
    summary=json.loads((directory/'reference_summary.json').read_text());old_cost=summary['cost']
    assert old_cost['cached_histories']==0 or all((directory/f'batch_{i+1:02d}_creation_cost.json').exists() for i in range(len(summary['batches'])))
    for i in range(len(summary['batches'])):
        dest=directory/f'batch_{i+1:02d}_creation_cost.json'
        if dest.exists():continue
        a=np.load(directory/f'batch_{i+1:02d}.npz');metas=[]
        for z,lp in zip(a['z'],a['logp']):
            if not np.isfinite(lp):continue
            theta=target.space.physical(z)
            for task in target.tasks:
                key=target.runner.cache_key(theta,task);meta=json.loads((target.runner.cache/(key+'.json')).read_text());metas.append(meta)
        cpu=sum(m['creation_cost_seconds'] for m in metas);wall=sum(m['creation_wall_seconds'] for m in metas)
        cost={'history_requests':len(metas),'native_histories':len(metas),'cached_histories':0,
            'native_cost_seconds_actual':cpu,'native_cost_seconds_cold':cpu,
            'native_wall_seconds_actual':wall,'native_wall_seconds_cold':wall,'cpu_time_measured':all(m['creation_cpu_time_measured'] for m in metas)}
        save_json(dest,{'cost':cost,'seconds':None,'provenance':'Reconstructed measured native creation CPU/process-wall from immutable first-run receipts; original frozen-phase summary confirms zero cache hits. Per-batch workflow elapsed time was not retained.'})
    rebuilt=sum(json.loads((directory/f'batch_{i+1:02d}_creation_cost.json').read_text())['cost']['native_cost_seconds_actual'] for i in range(len(summary['batches'])))
    if old_cost['cached_histories']==0:assert abs(rebuilt-old_cost['native_cost_seconds_actual'])<.02


def extend(noise_seed):
    target=target_for(noise_seed);directory=HERE/f'reference_{noise_seed}';old=load_reference(noise_seed);oldn=len(old['summary']['batches'])
    history=directory/'reference_before_extension'
    if not history.exists():
        history.mkdir()
        for name in ['reference_summary.json','reference_total_cost.json','physical_posterior.json']:
            if (directory/name).exists():shutil.copy2(directory/name,history/name)
    reconstruct_legacy_creation_costs(target,directory)
    start=len(target.runner.events);cpu0=time.process_time();wall0=time.perf_counter()
    ref=importance_reference(target,old['proposal'],directory,seed=noise_seed*100+1,batch_size=2048,min_ess=400,batches=oldn+1,workers=4,max_batches=oldn+8)
    current=ref['summary']['cost'];aggregate={}
    creations=[b['creation']['cost'] for b in ref['summary']['batches']]
    for key in current:
        aggregate[key]=all(c[key] for c in creations) if key=='cpu_time_measured' else sum(c[key] for c in creations)
    ref['summary'].update(cost_current_extension=current,cost=aggregate,
        final_population_extension_scope='Same original frozen q; new independent batches only. Retained states never tune proposals, acquisition or sampling.')
    save_json(directory/'reference_summary.json',ref['summary'])
    extension={'cost':target.cost_snapshot(start),'python_cpu_seconds':time.process_time()-cpu0,
        'wall_seconds':time.perf_counter()-wall0,'old_batches':oldn,'new_batches':len(ref['summary']['batches']),
        'scope':'Validation-reference extension only; zero deployment/acquisition/proposal use.'}
    save_json(directory/f'extension_from_{oldn}_batches_cost.json',extension)
    total_path=directory/'reference_total_cost.json';total=json.loads(total_path.read_text())
    if 'initial_creation' not in total:total={'initial_creation':total,'extensions':[]}
    total['extensions'].append(extension);initial=total['initial_creation']['this_invocation']
    all_cost={key:(initial[key] and all(e['cost'][key] for e in total['extensions'])) if key=='cpu_time_measured' else initial[key]+sum(e['cost'][key] for e in total['extensions']) for key in initial}
    total['all_reference_cost']=all_cost;total['all_reference_phase_wall_seconds']=total['initial_creation']['wall_seconds']+sum(e['wall_seconds'] for e in total['extensions'])
    total['scope']='Initial reference creation plus all independent frozen-q extensions; validation only. Phase elapsed times exclude idle intervals between invocations.'
    save_json(total_path,total)
    physical_summary(noise_seed)


def rescore(noise_seed):
    target=target_for(noise_seed);ref=load_reference(noise_seed);history=HERE/'metric_history_before_reference_extension';history.mkdir(exist_ok=True)
    for directory in sorted((HERE/f'designs_{noise_seed}').glob('seed*')):
        path=directory/'training_summary.json'
        if not path.exists():continue
        report=json.loads(path.read_text());saved=history/f'{noise_seed}_{directory.name}_training_summary.json'
        if not saved.exists():shutil.copy2(path,saved)
        cpu0=time.process_time();wall0=time.perf_counter();metrics=[]
        for epoch in range(25):
            problem=load_problem(target,directory,epoch=epoch);m=qualified_metrics(problem,ref);metrics.append(m)
            if epoch<24:report['queries'][epoch]['metrics_before']=m
            else:report['metrics']=m
        report.setdefault('reference_metric_revalidations',[]).append({'population':len(ref['z']),'native_reference_ESS':ref['summary']['ess'],
            'python_cpu_seconds_validation_only':time.process_time()-cpu0,'wall_seconds_validation_only':time.perf_counter()-wall0,
            'old_report_preserved':str(saved),'native_calls':0,'acquisition_and_retained_sampler_changed':False})
        save_json(path,report);save_json(directory/'acquisition.json',report['queries']);save_json(directory/'fixed_design_revalidated_metrics.json',metrics)
        print('Re-scored',noise_seed,directory.name,'KLqualified',report['metrics']['KL_reliable'],flush=True)
    export_figures();synchronise_total_cost(noise_seed)


def synchronise_total_cost(noise_seed):
    directory=HERE/f'reference_{noise_seed}';path=directory/'reference_total_cost.json';total=json.loads(path.read_text())
    initial=total.get('initial_creation',total);extensions=[json.loads(p.read_text()) for p in sorted(directory.glob('extension_from_*_batches_cost.json'))]
    cost=initial['this_invocation'];all_cost={key:(cost[key] and all(e['cost'][key] for e in extensions)) if key=='cpu_time_measured' else cost[key]+sum(e['cost'][key] for e in extensions) for key in cost}
    save_json(path,{'initial_creation':initial,'extensions':extensions,'all_reference_cost':all_cost,
        'all_reference_phase_wall_seconds':initial['wall_seconds']+sum(e['wall_seconds'] for e in extensions),
        'scope':'Initial reference creation plus all independent frozen-q extensions; validation only. Phase elapsed times exclude idle intervals.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['extend','rescore']);p.add_argument('--noise-seed',type=int,default=20261116);args=p.parse_args()
    if args.stage=='extend':extend(args.noise_seed)
    else:rescore(args.noise_seed)
