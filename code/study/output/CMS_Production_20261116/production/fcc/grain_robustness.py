#!/usr/bin/env python3
"""Reference-only64->128grain sensitivity at identical primary observations."""
from run_fcc import *


def run():
    seed=20261116;base=HERE/f'noise_{seed}';out=base/'grain128_reference';out.mkdir(exist_ok=True)
    if (out/'comparison.json').exists():return
    old=load_reference(base/'continuous_reference');case=config()['case']
    for task in case['tasks']:task['grains']=128
    a=np.load(base/'observations.npz');manifest=json.loads((base/'observation_manifest.json').read_text())
    observations={'values':a['values'],'covariance':a['covariance'],'generating_responses':a['generating_responses'],'slices':manifest['slices']}
    target=NativeTarget(case,EXE,HERE/'grain128_reference_cache',observation_seed=seed,observations=observations)
    target.save_observation(out)
    proposal=StudentMixture.from_dict(json.loads((base/'continuous_reference/frozen_reference_proposal.json').read_text()))
    try:
        refined=importance_reference(target,proposal,out,seed=seed+1001,batch_size=1024,min_ess=400,batches=2,workers=4,max_batches=3)
    except RuntimeError as exc:
        if 'Original-likelihood reference has not met stability' not in str(exc):raise
        adapted,adapt_records=adapt_importance_proposal(target,proposal,seed=seed+1928,populations=2,population_size=512,workers=4,outdir=out/'own_reference_adaptation')
        refined=importance_reference(target,adapted,out/'adapted_final_reference',seed=seed+2928,batch_size=1024,min_ess=400,batches=2,workers=4,max_batches=8)
    paired=bool(np.array_equal(old['z'],refined['z'][:len(old['z'])]))
    coarse_summary=weighted_summary(old['z'],old['weights']);refined_summary=weighted_summary(refined['z'],refined['weights'])
    sd=np.sqrt(np.diag(coarse_summary['covariance']))
    comparison={'observations_identical':True,'paired_frozen_population_first2048':paired,'baseline_reference':str(base/'continuous_reference/reference_summary.json'),
            'mean_shift_in_baseline_SD':(refined_summary['mean']-coarse_summary['mean'])/sd,
            'quantile_shift_in_baseline_SD':(refined_summary['quantiles']-coarse_summary['quantiles'])/sd,
            'covariance_standardised_difference':(refined_summary['covariance']-coarse_summary['covariance'])/sd[:,None]/sd[None,:],
            'coarse_summary':coarse_summary,'refined_summary':refined_summary,
            'refined_ESS':refined['summary']['ess'],'refined_logZ_MCSE':refined['summary']['logZ_MCSE_delta'],
            'logZ_change':refined['summary']['logZ']-old['summary']['logZ'],
            'refined_target_used_by64grain_deployment':False,
            'interpretation':'Finite orientation-aggregate sensitivity under the same64grain-generated virtual observations, not experimental or orientation convergence validation.'}
    if paired and len(old['z'])==len(refined['z']):
        n=len(old['z']);comparison['paired_logZ_change_MCSE_delta']=np.sqrt(n/(n-1)*np.sum((old['weights']-refined['weights'])**2))
    rng=np.random.default_rng(seed+4004);z64=old['z'][rng.choice(len(old['z']),128,p=old['weights'])]
    rng=np.random.default_rng(seed+4004);z128=refined['z'][rng.choice(len(refined['z']),128,p=refined['weights'])]
    original_target=make_target(seed);pred64=next(t for t in original_target.case['tasks'] if t['role']=='prediction')
    pred128=next(t for t in case['tasks'] if t['role']=='prediction')
    predictive={}
    for label,native,z,task in [('grains64',original_target,z64,pred64),('grains128',target,z128,pred128)]:
        with ThreadPoolExecutor(max_workers=4) as pool:y=np.asarray(list(pool.map(lambda x:native.evaluate(native.space.physical(x),task)['vector'],z)))*20
        predictive[label]={'mean_MPa':y.mean(axis=0),'mean_MCSE_MPa':y.std(axis=0,ddof=1)/np.sqrt(len(y)),
                           'quantiles_MPa':np.quantile(y,[.025,.5,.975],axis=0),'draws':len(y)}
        np.savez_compressed(out/f'{label}_heldout_predictions.npz',unit_states=z,stress_MPa=y)
    comparison['heldout_predictions']=predictive
    difference=predictive['grains128']['mean_MPa']-predictive['grains64']['mean_MPa']
    comparison['heldout_mean_shift_RMSE_MPa']=np.sqrt(np.mean(difference**2))
    comparison['heldout_mean_shift_max_MPa']=np.max(abs(difference))
    comparison['validation_cost']=target.cost_snapshot()
    save_json(out/'comparison.json',comparison);target.save_events(out/'all_native_events.json.gz')
    print('FCCgrain128 ESS',comparison['refined_ESS'],'mean shifts',comparison['mean_shift_in_baseline_SD'],flush=True)

if __name__=='__main__':run()
