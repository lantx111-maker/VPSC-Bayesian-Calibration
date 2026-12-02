"""Rebuild proposal covariance at stored observed-data fits without a large floor."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from scipy.special import logit
from hcp_inference import load_target,LogitStudentMixture
from production_common import save_json
from production_hcp import save_events


if __name__=='__main__':
    where=HERE/'full/20261116/inference_warmup';target=load_target();target.phase='native_covariance_floor_repair_v3'
    previous=json.loads((where/'original_proposal_warmup.json').read_text());step=.012
    fitted=np.array([row['map_candidate'] for row in previous['fits']]);shifts=[];denominators=[]
    for z in fitted:
        ds=[]
        for j in range(target.space.d):
            lo=z.copy();hi=z.copy();lo[j]=max(1e-6,z[j]-step);hi[j]=min(1-1e-6,z[j]+step)
            shifts.extend([lo,hi]);ds.append(hi[j]-lo[j])
        denominators.append(ds)
    # This repair must not silently exceed the active3+1 native worker budget.
    # If any stencil differs, defer native recomputation to its own native slot.
    missing=[]
    for z in shifts:
        for task in target.tasks:
            key=target.runner.cache_key(target.space.physical(z),task)
            if not (target.runner.cache/(key+'.json')).exists():missing.append((key,z,task['name']))
    if missing:
        save_json(where/'repair_missing_cache.json',missing)
        raise RuntimeError(f'{len(missing)} stencil histories are not cache-identical; defer repair to native worker budget')
    start=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=3) as pool:r=np.asarray(list(pool.map(target.residual,shifts)))
    means=[];covs=[];units=[];jacs=[];records=[]
    for i,z in enumerate(fitted):
        rr=r[i*24:(i+1)*24]
        J=np.column_stack([(rr[2*j+1]-rr[2*j])/denominators[i][j] for j in range(target.space.d)])
        e,U=np.linalg.eigh(J.T@J);unit=(U*(1/np.maximum(e,8.))[None,:])@U.T
        T=np.diag(1/(z*(1-z)));c=T@unit@T
        ce,V=np.linalg.eigh(c);fixed=(V*np.clip(ce,1e-6,12.)[None,:])@V.T
        units.append(unit);jacs.append(J);means.extend([logit(z),logit(z)]);covs.extend([fixed*1.5,fixed*4.])
        records.append({'observed_data_fit':z,'native_jacobian_singular_values':np.linalg.svd(J,compute_uv=False),
            'unfloored_logit_eigenvalues':ce,'corrected_logit_eigenvalues':np.clip(ce,1e-6,12.),
            'removed_variance_floor':.02,'numerical_ridge':1e-6,'weak_unit_precision_floor':8.})
    proposal=LogitStudentMixture(np.tile([.75,.25],len(fitted)),means,covs,uniform_weight=.025)
    save_json(where/'base_proposal_native_scale_v3.json',proposal.serialise())
    np.savez_compressed(where/'native_covariance_repair_v3.npz',fitted_states=fitted,native_jacobians=np.array(jacs),
        unit_covariances=np.array(units),rw_proposal_covariance=np.mean(units,axis=0)*(2.38**2/12)+np.eye(12)*1e-8)
    save_json(where/'native_covariance_repair_v3.json',{'status':'corrected native-scale covariance; independent original-likelihood validation pending',
        'records':records,'cache_stencil_histories':len(shifts)*4,'actual_native_calls_expected':0,
        'cost':target.cost_snapshot(),'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,
        'truth_or_reference_used':False,'source_fit_report':str(where/'original_proposal_warmup.json')})
    save_events(target,where/'native_covariance_repair_v3_events.json.gz')
    print('repaired native proposal',target.cost_snapshot(),flush=True)
