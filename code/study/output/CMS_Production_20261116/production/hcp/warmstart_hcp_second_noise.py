"""Chronological known deployment-q warmstart; no reference quantities used."""
from pathlib import Path
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from production_hcp import proposal_from,save_events
from refine_hcp_deployment import mixture_from_own_states
from production_common import importance_weights,save_json


def main():
    warmup=HERE/'full/20261117/inference_warmup'
    # A resumed chronological warmstart has already archived the provisional
    # independent summary, before its first native population is complete.
    while not ((warmup/'final_warmup_summary.json').exists() or
               (warmup/'final_warmup_summary_independent_lowESS_v1.json').exists()):time.sleep(1)
    # The independent-only provisional q was never used in retained sampling.
    # Its own native fits are still used for the walk covariance; obsolete
    # low-ESS pilots remain development costs in the complete study ledger.
    if (warmup/'SAMPLING_KERNEL_SEALED.json').exists():return
    for name in ['frozen_inference_proposal.json','final_warmup_summary.json']:
        p=warmup/name;dest=warmup/(p.stem+'_independent_lowESS_v1'+p.suffix)
        if p.exists() and not dest.exists():p.rename(dest)
    source=HERE/'full/20261116/inference_warmup/frozen_inference_proposal_v5.json'
    proposal=proposal_from(source);target=load_target(20261117);out=warmup/'chronological_warmstart_v2';out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();cpu=time.process_time();records=[]
    target.phase='noise17_own_original_pilots_chronological_deployment_q16_warmstart'
    try:
        for epoch in range(3):
            path=out/f'pilot_{epoch+1:02d}.npz'
            if path.exists():a=np.load(path);z=a['z'];lp=a['logp'];lq=a['logq']
            else:
                rng=np.random.default_rng(20261117+91119+epoch*104729);z=proposal.sample(1536,rng);lp=target.batch(z,4);lq=proposal.logpdf(z)
                np.savez_compressed(path,z=z,logp=lp,logq=lq)
            w,e,lz=importance_weights(lp,lq);records.append({'population':epoch+1,'n':len(z),'ESS':e,'logZ':lz,'maximum_weight':float(w.max()),
                'valid_fraction':float(np.isfinite(lp).mean()),'proposal_before':proposal.serialise()})
            if epoch<2:proposal=mixture_from_own_states(proposal,z,w,retained_weight=.35,clusters=6)
            save_json(out/'pilot_diagnostics.json',records);print('noise17 known-q warmstart pilot',epoch+1,'ESS',e,'logZ',lz,flush=True)
        save_json(warmup/'frozen_inference_proposal.json',proposal.serialise())
        summary={'source':'noise16 own deployment qV5 chronological warmstart, adapted only with original noise17 native pilot weights',
            'upstream_q16_source':str(source),'native_reference_proposal_covariance_or_states_used':False,
            'charge_all_upstream_q16_warmup_training_dependencies_to_both_modes':True,'retained_noise17_observations_and_chains_independent':True,
            'own_final_validation_ESS':e,'own_final_validation_n':len(z),'cost':target.cost_snapshot(),
            'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,
            'RW_covariance_source':'noise17 own native_Jacobian fits; previous independent lowESS pilots not used by final q'}
        save_json(warmup/'final_warmup_summary.json',summary)
        save_json(warmup/'SAMPLING_KERNEL_SEALED.json',{'proposal':str(warmup/'frozen_inference_proposal.json'),
            'RW_covariance':str(warmup/'frozen_RW_covariances.npz'),'component_probability':.5,'final_own_native_validation_ESS':e,
            'coordinate_map_and_exact_Jacobian':'same independently verified conditional Voce transform; fixed gamma.15',
            'all_changes_after_this_point':'No q/covariance/screen changes during retained sampling'})
    finally:save_events(target,out/'native_events.json.gz')


if __name__=='__main__':main()
