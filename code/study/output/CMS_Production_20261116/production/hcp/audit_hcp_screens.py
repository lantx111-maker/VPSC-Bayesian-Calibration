"""Matched one-step screen audit reusing own native RW tuning evaluations."""
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from production_hcp import load_problem
from production_common import marginal_screen,save_json


if __name__=='__main__':
    where=HERE/'full/20261116';target=load_target();problem=load_problem(target,where/'training/conditional_17')
    fitted=np.load(where/'inference_warmup/native_covariance_repair_v3.npz')['fitted_states'];rows=[];started=time.process_time()
    for kind in ['unit','feature']:
        for j,start in enumerate(fitted):
            data=np.load(where/f'inference_warmup/RW_kernel_probe/{kind}_start{j+1}.npz')
            old=np.vstack([start,data['samples'][:-1]]);lpold=np.r_[target.exact(start),data['log_density'][:-1]]
            proposed=data['proposed_z'];lpnew=data['proposed_logp'];qr=data['component_log_q_reverse_minus_forward']
            valid=np.all((proposed>=0)&(proposed<=1),axis=1);mh=np.zeros(len(old))
            mh[valid]=np.exp(np.minimum(0.,lpnew[valid]-lpold[valid]+qr[valid]))
            for screen_kind,screen in [('mean',problem.loglike),('marginal',lambda z:marginal_screen(problem,z))]:
                sold=np.array([screen(z) for z in old]);snew=np.full(len(old),-np.inf)
                snew[valid]=np.array([screen(z) for z in proposed[valid]])
                stage1=np.zeros(len(old));accept=np.zeros(len(old))
                stage1[valid]=np.exp(np.minimum(0.,snew[valid]-sold[valid]+qr[valid]))
                accept[valid]=stage1[valid]*np.exp(np.minimum(0.,lpnew[valid]-lpold[valid]+sold[valid]-snew[valid]))
                squared_jump=np.sum((proposed-old)**2,axis=1)
                rows.append({'RW':kind,'start':j,'screen':screen_kind,'proposals':len(old),'prior_valid_proposals':int(valid.sum()),
                    'original_MH_expected_acceptance':float(mh.mean()),'DA_expected_acceptance':float(accept.mean()),
                    'expected_original_valid_calls':float(stage1.sum()),
                    'relative_ESJD_per_original_call':float((accept@squared_jump/max(stage1.sum(),1e-12))/(mh@squared_jump/max(valid.sum(),1)))})
    save_json(where/'inference_warmup/frozen_screen_audit.json',{'scope':'Matched one-step probabilities on short own-native warmup trajectories; not stationary ESS evidence',
        'rows':rows,'native_evaluations_added':0,'cached_start_dependencies':target.cost_snapshot(),
        'python_cpu_seconds':time.process_time()-started,'original_stage2_unchanged':True})
    print(rows,flush=True)
