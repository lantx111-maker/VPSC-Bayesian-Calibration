#!/usr/bin/env python3
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from run_fcc import *
from production_common import _surrogate_log_batch
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg import solve_triangular
from vpsc_opt.diagnostics import conditional_information


def attach_metrics(seed):
    target=make_target(seed);base=HERE/f'noise_{seed}';ref=load_reference(base/'continuous_reference');rows=[]
    for path in sorted(base.glob('design_*/*/training_summary.json')):
        summary=json.loads(path.read_text());out=path.parent
        case=copy.deepcopy(target.case)
        if summary['strategy']=='joint':case['groups']={'joint':[0,1,2]}
        trajectory=[]
        for epoch in range(13):
            gps={}
            for task in target.tasks:
                a=np.load(out/f'query_{epoch:02d}_{task["name"]}_gp.npz')
                gp=BlockGP(length_scale=a['length_scale'],nugget=float(a['nugget'])).fit(a['x'],a['y'],output_cov=a['output_covariance'],optimise=False)
                gps[task['name']]=gp
            problem=ActiveProblem(case,target.obs,gps,target.slices);metrics=posterior_metrics(problem,ref)
            trajectory.append({'completed_queries':epoch,**metrics})
        summary['metrics']=trajectory[-1];summary['metrics_trajectory_file']='native_reference_metrics.json'
        save_json(out/'native_reference_metrics.json',trajectory);save_json(path,summary)
        acquisitions=json.loads((out/'acquisition.json').read_text())
        for j,a in enumerate(acquisitions):a['metrics_before']=trajectory[j]
        save_json(out/'acquisition.json',acquisitions)
        rows.append({'noise_seed':seed,'design_seed':summary['seed'],'strategy':summary['strategy'],
                     **{k:v for k,v in trajectory[-1].items() if np.isscalar(v)},
                     'cold_native_CPU_seconds':summary['cost']['native_cost_seconds_cold'],
                     'actual_native_CPU_seconds':summary['cost']['native_cost_seconds_actual'],
                     'training_wall_seconds':summary['wall_seconds']})
    save_json(base/'control_comparison.json',rows)
    import csv
    if rows:
        with (base/'control_comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Attached continuous-reference metrics to {len(rows)} FCC controls',flush=True)


def validation(seed):
    target=make_target(seed);base=HERE/f'noise_{seed}';out=base/'native_validation';out.mkdir(exist_ok=True)
    ref=load_reference(base/'continuous_reference');infer=weighted_summary(ref['z'],ref['weights'])['mean']
    states={'generating':target.space.unit(target.case['truth']),'inferred_reference_mean':infer}
    main=copy.deepcopy(target.case);records=[]
    tasklist=main['tasks']
    for label,state in states.items():
        theta=target.space.physical(state)
        for task in tasklist:
            baseline=target.evaluate(theta,task)['vector']
            for variant in ('increment120','grains128','grains256','independent_texture'):
                c=copy.deepcopy(main);t=copy.deepcopy(task)
                if variant=='increment120':c['strain_steps']=60
                elif variant.startswith('grains'):t['grains']=int(variant[6:])
                else:t['texture_seed']=20261118
                r=VPSCRunner(EXE,c,HERE/'validation_cache');response=r.evaluate(theta,t)['vector'];difference=(response-baseline)*main['tau_ref_MPa']
                if 'run_dir' in r.memory[next(iter(r.memory))]:compress_new_run(r.memory[next(iter(r.memory))]['run_dir'])
                record={'state':label,'variant':variant,'task':task['name'],'unit_state':state,
                        'stress_RMSE_MPa':np.sqrt(np.mean(difference**2)),'stress_max_abs_MPa':np.max(abs(difference)),
                        'RMSE_over_sigma_error':np.sqrt(np.mean(difference**2))/3.2,'cost':sum(e['cost_seconds'] for e in r.events)}
                records.append(record)
                np.savez_compressed(out/f'{label}_{task["name"]}_{variant}.npz',baseline=baseline,variant=response,difference_MPa=difference,unit_state=state)
    # Original native finite-difference conditional information, with a step
    # sensitivity record because native printed output has finite precision.
    info=[]
    for step in (.003,.006,.012):
        for label,state in states.items():
            J=finite_difference(lambda z:target.predict(z)[0],state,step=step,valid=target.space.valid)
            S=solve_triangular(target.L,J,lower=True)
            info.append({'state':label,'unit_step':step,'singular_values':np.linalg.svd(S,compute_uv=False),
                         'group_conditional_eigenvalues':{name:np.linalg.eigvalsh(conditional_information(S,g)) for name,g in main['groups'].items()}})
    save_json(out/'refinement_and_texture_checks.json',records);save_json(out/'native_conditional_information.json',info)
    target.save_events(out/'main_target_validation_events.json.gz')
    print('FCC native refinement and texture checks complete',flush=True)


def predictions(seed):
    target=make_target(seed);base=HERE/f'noise_{seed}';out=base/'heldout_prediction';out.mkdir(exist_ok=True)
    ref=load_reference(base/'continuous_reference');rng=np.random.default_rng(seed+4004)
    prediction_task=next(t for t in target.case['tasks'] if t['role']=='prediction')
    generating=target.evaluate(target.case['truth'],prediction_task)['vector']
    populations={'native_reference':ref['z'][rng.choice(len(ref['z']),128,p=ref['weights'])]}
    for mode in ('mh','da'):
        p=base/f'corrected_{mode}'/'chains.npz'
        if p.exists():
            a=np.load(p);samples=a['unit_chains'][:,int(a['burn']):].reshape(-1,3)
            populations[mode]=samples[rng.choice(len(samples),128)]
    summary={}
    for label,z in populations.items():
        with ThreadPoolExecutor(max_workers=4) as pool:
            y=np.asarray(list(pool.map(lambda x:target.evaluate(target.space.physical(x),prediction_task)['vector'],z)))
        mean=y.mean(axis=0);q=np.quantile(y,[.025,.975],axis=0)
        future=y+rng.multivariate_normal(np.zeros(len(mean)),observation_covariance(target.case,mean,prediction_task),size=len(y))
        fq=np.quantile(future,[.025,.975],axis=0)
        summary[label]={'draws':len(z),'mean_stress_MPa':mean*20,'credible_95_MPa':q*20,
                        'future_observation_95_MPa':fq*20,'mean_RMSE_to_generating_MPa':np.sqrt(np.mean((mean-generating)**2))*20,
                        'fraction_strain_points_generating_in_credible95':np.mean((generating>=q[0])&(generating<=q[1]))}
        np.savez_compressed(out/f'{label}.npz',unit_states=z,predictions_MPa=y*20,generating_MPa=generating*20)
    if 'da' in summary:
        for mode in ('mh','da'):
            if mode in summary:
                summary[mode]['RMSE_of_mean_vs_native_reference_MPa']=np.sqrt(np.mean((np.asarray(summary[mode]['mean_stress_MPa'])-summary['native_reference']['mean_stress_MPa'])**2))
    summary['cost_validation_separate']=target.cost_snapshot();summary['task']=prediction_task
    summary['interpretation']='Virtual held-out path at fixed64grain texture; Monte Carlo intervals are not experimental validation.'
    save_json(out/'prediction_summary.json',summary)
    target.save_events(out/'native_events.json.gz')
    print('FCC original-solver held-out predictions complete',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['metrics','validation','predictions']);a.add_argument('--noise',type=int,default=20261116);args=a.parse_args()
    {'metrics':attach_metrics,'validation':validation,'predictions':predictions}[args.phase](args.noise)
