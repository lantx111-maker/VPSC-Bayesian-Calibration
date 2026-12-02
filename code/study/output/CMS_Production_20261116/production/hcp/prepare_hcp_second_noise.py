"""Data-derived, reference-isolated deployment warmup for noise replicate17."""
from pathlib import Path
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from auxiliary_hcp_references import native_feature_proposal
from hcp_feature_proposal import adapt_features
from refine_hcp_deployment import mixture_from_own_states
from production_hcp import save_events,proposal_from
from production_common import importance_weights,save_json


def main():
    target=load_target(20261117);where=HERE/'full/20261117';warmup=where/'inference_warmup';warmup.mkdir(parents=True,exist_ok=True)
    if (warmup/'frozen_inference_proposal.json').exists():return
    wall=time.perf_counter();cpu=time.process_time()
    try:
        base=native_feature_proposal(target,warmup,20261117+713,4)
        save_json(warmup/'initial_native_feature_proposal.json',base.serialise())
        proposal,records=adapt_features(target,base,warmup/'own_feature_pilots',seed=20269821,populations=3,population_size=1024,workers=4,purpose='deployment')
        last=np.load(warmup/'own_feature_pilots/adaptive_03.npz');w,ess,lz=importance_weights(last['logp'],last['logq'])
        proposal=mixture_from_own_states(proposal,last['z'],w,retained_weight=.35,clusters=6)
        # Freeze first, then measure an independent original-data validation
        # pilot. Those rows are excluded from all retained posterior estimates.
        save_json(warmup/'frozen_inference_proposal.json',proposal.serialise())
        rng=np.random.default_rng(20269991);z=proposal.sample(1024,rng);lp=target.batch(z,4);lq=proposal.logpdf(z);w,e,lz=importance_weights(lp,lq)
        np.savez_compressed(warmup/'own_final_q_validation.npz',z=z,logp=lp,logq=lq)
        a=np.load(warmup/'native_covariance_repair_v3.npz');feature=[]
        for state,C in zip(a['fitted_states'],a['unit_covariances']):
            J=proposal.transformation_jacobian(state);feature.append(J@C@J.T)
        covariance=np.mean(feature,axis=0)*(2.38**2/12)+np.eye(12)*1e-9
        np.savez_compressed(warmup/'frozen_RW_covariances.npz',unit=a['rw_proposal_covariance'],feature=covariance)
        save_json(warmup/'sampling_kernel_decision.json',{'selected':'feature','choice':'Same coordinate definition and50/50kernel as noise16; covariance from noise17 own native fits',
            'noise16_or_reference_covariance_used':False,'fixed_during_retained':True})
        save_json(warmup/'final_warmup_summary.json',{'source':'noise17 own observed responses, paired52pilot GP starts, native least squares/Jacobians and original-weighted pilots',
            'validation_ESS':e,'validation_logZ':lz,'truth_or_reference_used':False,'cost':target.cost_snapshot(),
            'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-wall,
            'original_parameter_dimension':12,'old_bad_floor_trials_repeated':False})
    finally:save_events(target,warmup/'native_events.json.gz')


if __name__=='__main__':main()
