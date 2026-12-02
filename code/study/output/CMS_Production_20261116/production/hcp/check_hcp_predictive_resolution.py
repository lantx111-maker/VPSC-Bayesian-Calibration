"""Paired native resolution effects under an accepted original posterior."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from hcp_native import HCPHierarchyRunner
from production_hcp import load_reference
from production_common import save_json
from export_hcp import csv_file


def main():
    source=HERE/'full/20261116/reference/frozen';reference=load_reference(source);base=load_target();case=base.case
    out=HERE/'resolution/20261116/posterior_paired_prediction';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261116+81231);ids=rng.choice(len(reference['z']),256,p=reference['weights'])
    z,inverse=np.unique(reference['z'][ids],axis=0,return_inverse=True);theta=base.space.physical(z)
    variants={}
    for label,grains,steps in [('base64_60',64,30),('grain128_60',128,30),('steps64_120',64,60),('refined128_120',128,60)]:
        c=copy.deepcopy(case);c['strain_steps']=steps
        for task in c['tasks']:task['grains']=grains
        variants[label]=(c,HCPHierarchyRunner(base.runner.executable,c,HERE/'cache'))
    arrays={};start=time.perf_counter();cpu=time.process_time()
    for label,(c,runner) in variants.items():
        for task in c['tasks']:
            filename=out/f'{label}__{task["name"]}.npz'
            if filename.exists():a=np.load(filename);r=a['unique_native_response'];np.testing.assert_allclose(a['unique_states'],z,rtol=0,atol=0)
            else:
                with ThreadPoolExecutor(max_workers=4) as pool:r=np.asarray(list(pool.map(lambda t:runner.evaluate(t,task)['vector'],theta)))
                np.savez_compressed(filename,unique_states=z,unique_native_response=r,reference_indices=ids,inverse=inverse)
            arrays[(label,task['name'])]=r[inverse];print(label,task['name'],len(z),flush=True)
    records=[];grid=np.linspace(case['strain_min'],case['strain_end'],21)
    for label in variants:
        if label=='base64_60':continue
        for task in case['tasks']:
            coarse=arrays[('base64_60',task['name'])];fine=arrays[(label,task['name'])];scale=np.r_[np.full(21,20.),np.ones(12)]
            difference=(fine-coarse)*scale;coarse=coarse*scale;fine=fine*scale
            for j in range(33):
                observable='von_Mises_Cauchy_stress' if j<21 else ['P2_cz','P4_cz','cx2_minus_cy2'][(j-21)%3] if j<30 else 'PTR_EFFR4'
                strain=grid[j] if j<21 else case['texture_strains'][(j-21)//3] if j<30 else case['texture_strains'][j-30]
                records.append({'material':'HCP12','noise_seed':20261116,'variant':label,'task':task['name'],'role':task['role'],
                    'observable':observable,'strain':strain,'unit':'MPa' if j<21 else '1','coarse_mean':coarse[:,j].mean(),'refined_mean':fine[:,j].mean(),
                    'mean_paired_difference':difference[:,j].mean(),'mean_difference_conditional_resampling_MCSE':difference[:,j].std(ddof=1)/np.sqrt(len(fine)),
                    'coarse_q025':np.quantile(coarse[:,j],.025),'coarse_q975':np.quantile(coarse[:,j],.975),
                    'refined_q025':np.quantile(fine[:,j],.025),'refined_q975':np.quantile(fine[:,j],.975),
                    'reference_ESS':reference['summary']['ess'],'posterior_draws':len(fine),'unique_states':len(z),
                    'scope':'paired forward-resolution effect under fixed original64/60 posterior; not a recalibrated fine-model posterior',
                    'source':str(out/f'{label}__{task["name"]}.npz')})
    csv_file(HERE/'native_resolution_predictive_effect.csv',records)
    save_json(out/'summary.json',{'native_reference_source':str(source),'original_reference_qualified':True,'original_reference_ESS':reference['summary']['ess'],
        'posterior_draws':256,'unique_states':len(z),'rows':len(records),'costs':{k:r.events for k,(c,r) in variants.items()},
        'wall_seconds':time.perf_counter()-start,'python_cpu_seconds':time.process_time()-cpu,
        'interpretation':'Predictive numerical sensitivity conditional on accepted coarse posterior; does not establish recalibrated fine-posterior invariance',
        'uncertainty':'MCSE shown is conditional resampling uncertainty; source original reference ESS/logZ/half diagnostics remain separate'})


if __name__=='__main__':main()
