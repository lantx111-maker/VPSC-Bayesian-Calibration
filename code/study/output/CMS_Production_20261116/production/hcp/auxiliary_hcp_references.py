"""Separately qualified second-noise and stress-only HCP reference posteriors."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target,original_warmup
from hcp_feature_proposal import VoceFeatureMixture,adapt_features
from production_hcp import load_reference,proposal_from,save_events
from production_common import importance_reference,importance_weights,save_json
from reweight_hcp_references import check_frozen_reweighting
from refine_hcp_deployment import mixture_from_own_states


def native_feature_proposal(target,path,seed,workers):
    cov=path/'native_covariance_repair_v3.npz'
    if not cov.exists():original_warmup(target,path,seed=seed,starts=2,max_nfev=12,workers=workers)
    a=np.load(cov);theta1=[target.case['full_parameters'][f][3] for f in ['basal','prismatic','pyramidal','twinning']]
    dummy=VoceFeatureMixture(target.space.lower,target.space.upper,theta1,[1.],[np.full(12,.5)],[np.eye(12)],gamma=.15)
    means=[];covariances=[]
    for z,c in zip(a['fitted_states'],a['unit_covariances']):
        J=dummy.transformation_jacobian(z);C=J@c@J.T+np.eye(12)*1e-8
        means.extend([dummy.transform(z)[0]]*2);covariances.extend([C*1.5,C*4.])
    return VoceFeatureMixture(target.space.lower,target.space.upper,theta1,np.tile([.75,.25],len(a['fitted_states'])),means,covariances,uniform_weight=.05)


def run(noise=20261117,stress_only=False,workers=4):
    source=HERE/'full/20261116/reference/frozen'
    where=HERE/('stress_only' if stress_only else 'full')/str(noise);where.mkdir(parents=True,exist_ok=True)
    accepted=where/'reference/frozen/reference_summary.json'
    if accepted.exists() and json.loads(accepted.read_text()).get('status')=='complete':return
    target=load_target(noise,stress_only);target.save_observation(where)
    start=time.perf_counter();cpu=time.process_time()
    try:
        overlap=check_frozen_reweighting(source,target,where,kind='stress_only' if stress_only else 'full_second_noise')
        if overlap['status']=='complete':return
        out=where/'reference/own_adaptive_training';out.mkdir(parents=True,exist_ok=True)
        frozen=where/'reference/frozen/frozen_reference_proposal.json'
        if frozen.exists():proposal=proposal_from(frozen)
        elif (out/'known_final_proposal.json').exists():proposal=proposal_from(out/'known_final_proposal.json')
        else:
            if stress_only:
                base=native_feature_proposal(target,out/'native_fits',noise+37291,workers)
            else:base=proposal_from(source/'frozen_reference_proposal.json')
            # Reweighting is adaptive proposal training only after a failed
            # overlap check. The new normalizer uses fresh independent draws.
            old=np.load(where/'frozen_reweighting_diagnostic/population.npz')
            if 1/np.sum(old['weights']**2)>=20:
                fitted=mixture_from_own_states(base,old['z'],old['weights'],retained_weight=.35,clusters=4)
                base=fitted
            base,records=adapt_features(target,base,out/'populations',seed=noise+22109,populations=2,population_size=1024,workers=workers,purpose='reference')
            last=np.load(out/'populations/adaptive_02.npz');w,e,lz=importance_weights(last['logp'],last['logq'])
            proposal=mixture_from_own_states(base,last['z'],w,retained_weight=.30,clusters=6)
            save_json(out/'known_final_proposal.json',proposal.serialise())
            save_json(out/'provenance.json',{'purpose':'reference-only; never used by deployment',
                'overlap_diagnostic_source':str(source),'adaptation_last_ESS':e,'adaptation_populations_excluded':True,
                'all_four_native_families_and_twelve_coefficients_preserved':True})
        reference=importance_reference(target,proposal,where/'reference/frozen',seed=noise+358211+(1000 if stress_only else 0),
            batch_size=1024,min_ess=400,batches=2,workers=workers,max_batches=256)
        base=target.base if stress_only else target
        vectors=np.full((len(reference['z']),len(base.obs.values)),np.nan)
        for i,z in enumerate(reference['z']):
            if target.space.valid(z):vectors[i]=base.predict(z)[0]
        np.savez_compressed(where/'reference/frozen/native_calibration_vectors.npz',z=reference['z'],full_native_vectors=vectors,
            valid=np.isfinite(reference['logp']))
    finally:
        phase=1
        while (where/f'aux_reference_phase_{phase:02d}_events.json.gz').exists():phase+=1
        save_events(target,where/f'aux_reference_phase_{phase:02d}_events.json.gz')
        save_json(where/f'aux_reference_phase_{phase:02d}_execution.json',{'cost':target.cost_snapshot(),'python_cpu_seconds':time.process_time()-cpu,
            'wall_seconds':time.perf_counter()-start,'reference_only':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--noise',type=int,default=20261117);p.add_argument('--stress-only',action='store_true')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--wait-for',type=Path);a=p.parse_args()
    if a.wait_for:
        while not a.wait_for.exists():time.sleep(1)
    run(a.noise,a.stress_only,a.workers)
