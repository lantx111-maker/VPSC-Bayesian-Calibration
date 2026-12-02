"""Separate local native information and posterior-averaged frozen-GP information."""
from pathlib import Path
import json
import sys
import time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from scipy.linalg import solve_triangular
from hcp_inference import load_target
from production_hcp import load_reference,load_problem
from production_common import save_json
from vpsc_opt.diagnostics import conditional_information
from vpsc_opt.space import finite_difference
from export_hcp import csv_file


def main():
    rows=[];cpu=time.process_time();wall=time.perf_counter()
    for noise in [20261116,20261117]:
        target=load_target(noise);warmup=HERE/'full'/str(noise)/'inference_warmup';a=np.load(warmup/'native_covariance_repair_v3.npz')
        ids=np.concatenate([np.arange(s.start,s.start+21) for s in target.slices.values()]);groups=target.case['groups']
        for mode,J in enumerate(a['native_jacobians']):
            mean_jac=target.L@J
            for observation_set,selected in [('stress_texture_PTR',np.arange(132)),('stress_only',ids)]:
                cov=target.obs.covariance[np.ix_(selected,selected)];S=solve_triangular(np.linalg.cholesky(cov),mean_jac[selected],lower=True)
                for family,group in groups.items():
                    matrix=conditional_information(S,group);eig=np.linalg.eigvalsh(matrix)
                    for rank,value in enumerate(eig):
                        rows.append({'material':'HCP12','noise_seed':noise,'observations':observation_set,'family':family,
                            'information_source':'native original finite difference at own data-fitted state','local_state':mode+1,
                            'eigenvalue_rank':rank+1,'conditional_information_eigenvalue':float(value),'conditional_information_trace':float(np.trace(matrix)),
                            'FD_unit_step':.012,'unit':'original prior-unit coordinate information','posterior_average':False,
                            'scope':'local conditional information; no global uniqueness claim','source':str(warmup/'native_covariance_repair_v3.npz')})
        problem=load_problem(target,HERE/'full'/str(noise)/'training/conditional_17')
        for observation_set,selected,directory in [('stress_texture_PTR',np.arange(132),'full'),('stress_only',ids,'stress_only')]:
            refdir=HERE/directory/str(noise)/'reference/frozen'
            if not (refdir/'reference_summary.json').exists() or json.loads((refdir/'reference_summary.json').read_text())['status']!='complete':continue
            reference=load_reference(refdir);rng=np.random.default_rng(noise+9221);chosen=rng.choice(len(reference['z']),256,p=reference['weights']);z=reference['z'][chosen]
            C=target.obs.covariance[np.ix_(selected,selected)];L=np.linalg.cholesky(C);matrices={name:[] for name in groups}
            for state in z:
                J=finite_difference(lambda q:problem.predictions(q)[0,0],state,step=1e-4,valid=target.space.valid)
                S=solve_triangular(L,J[selected],lower=True)
                for family,group in groups.items():matrices[family].append(conditional_information(S,group))
            saved={name:np.asarray(value) for name,value in matrices.items()};np.savez_compressed(refdir/'conditional_frozen_GP_information_samples.npz',unit_states=z,**saved)
            for family,M in saved.items():
                matrix=M.mean(axis=0);eig,U=np.linalg.eigh(matrix)
                # First-order eigenvalue influence u^T(M-E[M])u captures
                # conditional resampling uncertainty; source IS uncertainty and
                # GP derivative bias are separate limitations.
                for rank,value in enumerate(eig):
                    projected=np.einsum('i,nij,j->n',U[:,rank],M,U[:,rank])
                    rows.append({'material':'HCP12','noise_seed':noise,'observations':observation_set,'family':family,
                        'information_source':'frozen conditional17 GP sensitivity averaged under qualified native posterior','eigenvalue_rank':rank+1,
                        'conditional_information_eigenvalue':float(value),'conditional_information_trace':float(np.trace(matrix)),
                        'eigenvalue_conditional_resampling_MCSE_delta':float(projected.std(ddof=1)/np.sqrt(len(M))),
                        'posterior_average':True,'posterior_draws':256,'native_reference_ESS':reference['summary']['ess'],
                        'unit':'original prior-unit coordinate information','FD_unit_step':1e-4,
                        'scope':'frozen GP local sensitivity average; not native-global identifiability and not a full IS/GP error bound',
                        'source':str(refdir/'conditional_frozen_GP_information_samples.npz')})
    csv_file(HERE/'conditional_information.csv',rows)
    save_json(HERE/'conditional_information_definition.json',{'rows':len(rows),'formula':'S_g^T(I-S_-g pinv(S_-g)) S_g, S=L_obs^-1 J; all12nuisance/freecoordinates retained',
        'native_local_vs_GP_posterior':'Rows explicitly distinguish native local finite differences from posterior-averaged frozen-GP sensitivities',
        'native_evaluations_added':0,'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-wall,
        'limitation':'Full-rank/nonzero local sensitivities do not establish global parameter uniqueness; mechanism summaries and marginal SD need not narrow together'})
    print('conditional information rows',len(rows),flush=True)


if __name__=='__main__':main()
