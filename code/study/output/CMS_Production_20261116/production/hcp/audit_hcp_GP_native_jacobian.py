"""Matched-stencil native/frozen-GP Jacobian audit; no new native histories."""
from pathlib import Path
import hashlib
import json
import sys
import time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from scipy.linalg import solve_triangular,subspace_angles
from hcp_inference import load_target
from production_hcp import load_problem
from production_common import save_json
from vpsc_opt.diagnostics import conditional_information
from export_hcp import csv_file


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matched_jacobian(mean,z,step=.012):
    columns=[]
    for j in range(len(z)):
        lo=z.copy();hi=z.copy();lo[j]=max(1e-6,z[j]-step);hi[j]=min(1-1e-6,z[j]+step)
        columns.append((mean(hi)-mean(lo))/(hi[j]-lo[j]))
    return np.column_stack(columns)


def weak_basis(matrix):
    eig,basis=np.linalg.eigh(matrix);cut=max(1.,eig[0])+1e-8*max(1.,eig[-1])
    return eig,basis[:,eig<=cut]


def main():
    columns=[];groups=[];arrays={};sources=[];cpu=time.process_time();wall=time.perf_counter()
    for noise in [20261116,20261117]:
        target=load_target(noise);where=HERE/'full'/str(noise);nativefile=where/'inference_warmup/native_covariance_repair_v3.npz'
        a=np.load(nativefile);problem=load_problem(target,where/'training/conditional_17')
        gpfiles=[where/'training/conditional_17'/f'query_48_{t["name"]}_gp.npz' for t in target.tasks]
        provenance={'noise':noise,'native_Jacobian':{'path':str(nativefile),'sha256':digest(nativefile)},
            'GP_checkpoint':[{'path':str(p),'sha256':digest(p)} for p in gpfiles],
            'observations_sha256':digest(HERE/f'observations_{noise}.npz')};sources.append(provenance)
        for state_index,(z,native) in enumerate(zip(a['fitted_states'],a['native_jacobians'])):
            raw=matched_jacobian(lambda q:problem.predictions(q)[0,0],z,.012)
            gp=solve_triangular(target.L,raw,lower=True);difference=gp-native
            frobenius=np.linalg.norm(difference,'fro')/np.linalg.norm(native,'fro')
            prefix=f'noise{noise}_fit{state_index+1}';arrays[prefix+'_unit_state']=z
            arrays[prefix+'_native_whitened_J']=native;arrays[prefix+'_GP_whitened_J']=gp
            for j,name in enumerate(target.space.names):
                n=np.linalg.norm(native[:,j]);g=np.linalg.norm(gp[:,j])
                columns.append({'material':'HCP12','noise_seed':noise,'data_fit_state':state_index+1,'parameter':name,
                    'native_column_L2':n,'GP_column_L2':g,'error_column_L2':float(np.linalg.norm(difference[:,j])),
                    'relative_column_error':float(np.linalg.norm(difference[:,j])/max(n,1e-15)),
                    'column_cosine':float(native[:,j]@gp[:,j]/max(n*g,1e-15)),
                    'relative_Frobenius_error':float(frobenius),'unit_FD_step':.012,
                    'matched_stencil':'lo=max(1e-6,z-.012), hi=min(1-1e-6,z+.012); denominator hi-lo',
                    'whitening':'same saved full132x132observation covariance for native and GP',
                    'native_source':str(nativefile),'GP_source':str(where/'training/conditional_17/query_48_*_gp.npz')})
            for family,indices in target.case['groups'].items():
                fn=conditional_information(native,indices);fg=conditional_information(gp,indices)
                en,bn=weak_basis(fn);eg,bg=weak_basis(fg);angle=np.rad2deg(subspace_angles(bn,bg))
                groups.append({'material':'HCP12','noise_seed':noise,'data_fit_state':state_index+1,'family':family,
                    **{f'native_eigenvalue_{j+1}':float(v) for j,v in enumerate(en)},**{f'GP_eigenvalue_{j+1}':float(v) for j,v in enumerate(eg)},
                    'relative_conditional_information_Frobenius_error':float(np.linalg.norm(fn-fg,'fro')/max(np.linalg.norm(fn,'fro'),1e-15)),
                    'native_weak_subspace_dimension':bn.shape[1],'GP_weak_subspace_dimension':bg.shape[1],
                    'weak_subspace_principal_angle_max_deg':float(angle.max()),'weak_subspace_principal_angles_deg':json.dumps(angle.tolist()),
                    'weak_selection':'eigenvalue<=max(1,smallest)+1e-8*max(1,largest), matching manuscript weak-summary definition',
                    'scope':'posthoc same-stencil/same-covariance local audit; never fed to acquisition, q or chains',
                    'source':str(HERE/'GP_native_jacobian_audit_arrays.npz')})
                arrays[prefix+'_'+family+'_native_conditional_information']=fn;arrays[prefix+'_'+family+'_GP_conditional_information']=fg
    csv_file(HERE/'GP_native_jacobian_columns.csv',columns);csv_file(HERE/'GP_native_conditional_information.csv',groups)
    np.savez_compressed(HERE/'GP_native_jacobian_audit_arrays.npz',**arrays)
    save_json(HERE/'GP_native_jacobian_audit.json',{'native_histories_added':0,'states':'two own data-fitted native LS states pernoise; no generating/reference states used',
        'column_rows':len(columns),'conditional_group_rows':len(groups),'sources':sources,'audit_script_sha256':digest(__file__),
        'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-wall,
        'limitation':'Local derivatives can show response approximation defects but do not establish global posterior equivalence or uniqueness'})
    print('matched Jacobian audit',len(columns),'columns',len(groups),'groups',flush=True)


if __name__=='__main__':main()
