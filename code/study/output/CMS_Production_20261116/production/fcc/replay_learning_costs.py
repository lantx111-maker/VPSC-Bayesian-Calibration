#!/usr/bin/env python3
"""Measure GP/acquisition Python CPU at saved decisions without native calls.

Earlier FCC runs retained final CPU totals but no checkpoint clocks. This
explicit cost-only replay evaluates the same acquisition computations and then
retains the recorded decisions. It does not replace scientific learning runs.
"""
from run_fcc import *
import production_common as common


def run():
    original_select=common.select_query
    for seed in [20261116,20261117]:
        base=HERE/f'noise_{seed}';a=np.load(base/'observations.npz');manifest=json.loads((base/'observation_manifest.json').read_text())
        obs={'values':a['values'],'covariance':a['covariance'],'slices':manifest['slices'],'generating_responses':a['generating_responses']}
        for sf in sorted(base.glob('design_*/*/training_summary.json')):
            summary=json.loads(sf.read_text());source=sf.parent;out=source/'decision_cost_replay'
            if (out/'verification.json').exists():continue
            queries=json.loads((source/'acquisition.json').read_text());index=[0]
            target=NativeTarget(config()['case'],EXE,HERE/'native_cache',observation_seed=seed,observations=obs)
            evaluate=target.evaluate
            def cached_only(theta,task):
                key=target.runner.cache_key(theta,task)
                if not (target.runner.cache/(key+'.json')).exists():raise RuntimeError('Cost replay would trigger native call')
                return evaluate(theta,task)
            target.evaluate=cached_only
            def replay_select(*args,**kwargs):
                original_select(*args,**kwargs)
                q=copy.deepcopy(queries[index[0]]);q['z']=np.asarray(q['z']);index[0]+=1
                return q
            common.select_query=replay_select
            problem,report=common.train_strategy(target,out,strategy=summary['strategy'],seed=summary['seed'],pilot=16,active=12,
                        posterior_states=32,surrogate_steps=140,candidate_count=64,workers=4,reference=None)
            equal=True
            for task in target.tasks:
                old=np.load(source/f'query_12_{task["name"]}_gp.npz');new=np.load(out/f'query_12_{task["name"]}_gp.npz')
                for k in ('x','y','length_scale','output_covariance'):equal=equal and np.array_equal(old[k],new[k])
            proof={'scientific_run_replaced':False,'recorded_decisions_retained_after_full_acquisition_computation':True,
                   'all_frozen_GP_arrays_bitwise_equal':bool(equal),'native_calls':report['cost']['native_histories'],
                   'python_cpu_interpretation':'Measured acquisition/GP decision replay with cached native histories; original per-checkpoint Python clocks were not retained.',
                   'original_final_python_cpu_seconds':summary['python_cpu_seconds'],'replay_final_python_cpu_seconds':report['python_cpu_seconds']}
            save_json(out/'verification.json',proof)
            if not equal or proof['native_calls']:raise RuntimeError('Cost replay was not exact/no-native')
    common.select_query=original_select
    print('FCC cost-only decision replays complete',flush=True)

if __name__=='__main__':run()
