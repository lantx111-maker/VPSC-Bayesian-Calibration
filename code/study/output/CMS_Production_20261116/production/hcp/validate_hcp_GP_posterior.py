"""Original-response checks at qualified GP-posterior draws; validation only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from export_hcp import checkpoint_problem
from hcp_gp_reference import batch_loglike
from production_hcp import save_events
from production_common import save_json


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-for',type=Path);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--draws',type=int,default=512);p.add_argument('--observation-seed',type=int,default=20261116);args=p.parse_args()
    if args.wait_for:
        while not args.wait_for.exists():time.sleep(.5)
    where=HERE/'full'/str(args.observation_seed);training=where/'training/conditional_17';gdir=training/'query_48_GP_reference'
    gs=json.loads((gdir/'gp_reference_summary.json').read_text())
    if gs['status']!='complete' or gs['ESS']<400:raise RuntimeError('GP posterior integration is not qualified')
    gp=np.load(gdir/'gp_reference_population.npz');rng=np.random.default_rng(20267119+(args.observation_seed-20261116)*104729)
    ids=rng.choice(len(gp['z']),args.draws,replace=True,p=gp['weights']);z=gp['z'][ids]
    uz,inverse=np.unique(z,axis=0,return_inverse=True)
    target=load_target(args.observation_seed);target.phase='reverse_KL_and_heldout_GP_posterior_validation'
    problem=checkpoint_problem(target,training,'conditional',48);hold=next(t for t in target.case['tasks'] if t['role']=='prediction')
    started=time.perf_counter();cpu=time.process_time()
    def original(state):
        prediction=target.predict(state)[0]
        heldout=target.evaluate(target.space.physical(state),hold)['vector']
        return prediction,heldout
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(original,uz))
        predictions=np.array([r[0] for r in results])[inverse];held=np.array([r[1] for r in results])[inverse]
        native=np.array([target.obs.logpdf(y) for y in predictions]);approx=batch_loglike(problem,z);delta=approx-native
        out=training/'query_48_original_GPposterior_validation.npz'
        np.savez_compressed(out,reference_indices=ids,unit_states=z,native_calibration=predictions,native_heldout=held,
                            original_loglike=native,GPmean_loglike=approx,loglike_difference=delta)
        report={'status':'original evaluations complete; normaliser combination checked separately','draws':args.draws,
            'unique_original_states':len(uz),'qualified_GP_reference_ESS':gs['ESS'],'GP_logZ':gs['logZ'],
            'GP_logZ_MCSE':gs['logZ_MCSE_delta'],'mean_loglike_difference':float(delta.mean()),
            'conditional_resampling_mean_MCSE':float(delta.std(ddof=1)/np.sqrt(len(delta))),
            'scope':'Posterior draws from independently qualified frozen GP importance population; no observation noise added to heldout latent histories',
            'GP_finite_population_uncertainty':'Retained separately via source IS ESS, independent-half checks and normaliser MCSE; conditional resampling MCSE is not a complete GP-reference error bound',
            'cost':target.cost_snapshot(),'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-started,
            'source_GP_reference':str(gdir),'source_original_arrays':str(out),'fed_back_to_inference_or_acquisition':False}
        save_json(training/'query_48_original_GPposterior_validation.json',report)
        print('completed original GP posterior checks',len(uz),'unique',flush=True)
    finally:save_events(target,training/'query_48_original_GPposterior_validation_events.json.gz')
