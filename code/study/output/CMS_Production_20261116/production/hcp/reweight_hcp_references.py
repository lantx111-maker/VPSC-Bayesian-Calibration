"""Reuse frozen native response populations for separately checked likelihoods."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from hcp_inference import load_target
from production_hcp import load_reference
from production_common import importance_weights,weighted_summary,save_json
from vpsc_opt.likelihood import GaussianObservation
import numpy as np


def check_frozen_reweighting(source,target,where,observations=None,kind='full'):
    source=Path(source);where=Path(where);where.mkdir(parents=True,exist_ok=True)
    reference=load_reference(source);vectors=np.load(source/'native_calibration_vectors.npz')['full_native_vectors']
    observation=target.obs if observations is None else observations
    ids=target.ids if hasattr(target,'ids') else np.arange(vectors.shape[1])
    valid=np.all(np.isfinite(vectors),axis=1)
    logp=np.full(len(vectors),-np.inf);delta=observation.values-vectors[valid][:,ids]
    logp[valid]=observation.normalisation-.5*np.einsum('ni,ij,nj->n',delta,observation.precision,delta)
    w,ess,lz=importance_weights(logp,reference['logq']);s=weighted_summary(reference['z'],w)
    half=len(w)//2;w1,e1,l1=importance_weights(logp[:half],reference['logq'][:half]);w2,e2,l2=importance_weights(logp[half:],reference['logq'][half:])
    s1=weighted_summary(reference['z'][:half],w1);s2=weighted_summary(reference['z'][half:],w2)
    sd=np.sqrt(np.maximum(np.diag(s['covariance']),1e-14));mean_error=float(np.max(abs(s1['mean']-s2['mean'])/sd))
    qualified=ess>=400 and min(e1,e2)>=400/3 and abs(l1-l2)<.2 and mean_error<.2
    report={'status':'complete' if qualified else 'overlap_unqualified','kind':kind,'n':len(w),'ess':ess,'logZ':lz,
        'logZ_MCSE_delta':float(np.sqrt(max((len(w)*(w@w)-1)/(len(w)-1),0.))),
        'independent_half_ess':[e1,e2],'independent_half_logZ_difference':abs(l1-l2),
        'independent_half_mean_discrepancy_sigma':mean_error,'weighted_summary':s,
        'source_frozen_reference':str(source),'same_known_frozen_proposal':True,
        'source_adaptive_pilots_excluded':True,'original_native_evaluations_added':0,
        'physical_response_reuse':'Full same-physics native response vectors retained for every independent original frozen proposal state'}
    diag=where/'frozen_reweighting_diagnostic';save_json(diag/'summary.json',report)
    np.savez_compressed(diag/'population.npz',z=reference['z'],logp=logp,logq=reference['logq'],weights=w)
    if qualified:
        out=where/'reference/frozen';out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'reference_population.npz',z=reference['z'],logp=logp,logq=reference['logq'],weights=w)
        report['batches']=reference['summary']['batches'];report['reference_cost_separate']=True
        report['source_batch_logZs_not_target_specific']=True
        save_json(out/'reference_summary.json',report)
        shutil.copy2(source/'frozen_reference_proposal.json',out/'frozen_reference_proposal.json')
        # A hard link preserves identical compact arrays without duplicating
        # physical data or changing the source artifact.
        dest=out/'native_calibration_vectors.npz'
        if not dest.exists():os.link(source/'native_calibration_vectors.npz',dest)
        target.save_observation(where)
    print(kind,report['status'],'ESS',ess,'half logZ gap',abs(l1-l2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-noise',type=int,default=20261116)
    p.add_argument('--target-noise',type=int,default=20261117);p.add_argument('--stress-only',action='store_true')
    args=p.parse_args();source=HERE/'full'/str(args.source_noise)/'reference/frozen'
    target=load_target(args.target_noise,args.stress_only)
    where=HERE/('stress_only' if args.stress_only else 'full')/str(args.target_noise)
    check_frozen_reweighting(source,target,where,kind='stress_only' if args.stress_only else 'full_second_noise')
