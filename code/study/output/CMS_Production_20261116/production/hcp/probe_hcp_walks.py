"""Bounded original-target unit/Voce-feature RW tuning, before retained chains."""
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
from production_hcp import proposal_from,save_events
from production_common import independence_sample,save_json
from hcp_feature_walk import feature_mixture_sample


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-for',type=Path);p.add_argument('--steps',type=int,default=80)
    a=p.parse_args()
    if a.wait_for:
        while not a.wait_for.exists():time.sleep(.5)
    where=HERE/'full/20261116/inference_warmup';target=load_target();target.phase='own_original_RW_kernel_tuning'
    proposal=proposal_from(where/'frozen_inference_proposal.json');source=np.load(where/'native_covariance_repair_v3.npz')
    starts=source['fitted_states'];unit_cov=source['rw_proposal_covariance'];feature_cov=[]
    for z,cov in zip(starts,source['unit_covariances']):
        J=proposal.transformation_jacobian(z);feature_cov.append(J@cov@J.T)
    feature_cov=np.mean(feature_cov,axis=0)*(2.38**2/12)+np.eye(12)*1e-9
    np.savez_compressed(where/'frozen_RW_covariances.npz',unit=unit_cov,feature=feature_cov)
    out=where/'RW_kernel_probe';out.mkdir(parents=True,exist_ok=True);records=[]
    started=time.perf_counter();cpu=time.process_time()
    try:
        for kind,cov,sampler in [('unit',unit_cov,independence_sample),('feature',feature_cov,feature_mixture_sample)]:
            for j,start in enumerate(starts):
                e0=len(target.runner.events);begun=time.perf_counter()
                r=sampler(target.exact,target.exact,proposal,start,steps=a.steps,seed=20266151+j,mode='mh',
                    rw_covariance=cov,independence_probability=0.)
                chain=np.vstack([start,r['samples']]);jump=np.diff(chain,axis=0)
                records.append({'kind':kind,'start':j,'steps':a.steps,'acceptance':r['accepted']/a.steps,
                    'unit_ESJD':float(np.mean(np.sum(jump*jump,axis=1))),
                    'whitened_ESJD':float(np.mean(np.einsum('ni,ij,nj->n',jump,np.linalg.inv(np.mean(source['unit_covariances'],axis=0)),jump))),
                    'logp_range':[float(r['log_density'].min()),float(r['log_density'].max())],
                    'cost':target.cost_snapshot(e0),'wall_seconds':time.perf_counter()-begun})
                np.savez_compressed(out/f'{kind}_start{j+1}.npz',samples=r['samples'],log_density=r['log_density'],**r['proposal_trace'])
                save_json(out/'progress.json',records);print('RW probe',records[-1],flush=True)
        means={k:{metric:float(np.mean([r[metric] for r in records if r['kind']==k])) for metric in ['acceptance','unit_ESJD','whitened_ESJD']} for k in ['unit','feature']}
        # A short tuning probe does not establish posterior convergence. Require
        # a clear jump improvement before replacing the already validated unit RW.
        selected='feature' if means['feature']['unit_ESJD']>1.25*means['unit']['unit_ESJD'] and means['feature']['acceptance']>=.1 else 'unit'
        report={'selected':selected,'rule':'feature only if own-data mean unit ESJD improves by>25% with acceptance>=.10',
            'means':means,'records':records,'warmup_only':True,'posterior_convergence_claim':False,
            'covariance_source':str(where/'native_covariance_repair_v3.npz'),'frozen_covariances':str(where/'frozen_RW_covariances.npz'),
            'truth_or_reference_covariance_used':False,'same_kernel_for_DA_and_MH':True,
            'cost':target.cost_snapshot(),'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-started}
        save_json(where/'sampling_kernel_decision.json',report)
    finally:save_events(target,out/'native_events.json.gz')
