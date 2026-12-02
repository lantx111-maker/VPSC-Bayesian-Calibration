"""Independently qualify GP-only learning-curve milestone normalisers."""
from pathlib import Path
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from hcp_inference import load_target
from hcp_gp_reference import qualify_gp_posterior
from export_hcp import checkpoint_problem
from production_common import save_json


if __name__=='__main__':
    records=[]
    for noise in [20261116,20261117]:
        target=load_target(noise)
        for seed in [17,29,43,61,89]:
            for strategy in ['conditional','density','joint','space_filling']:
                path=HERE/'full'/str(noise)/'training'/f'{strategy}_{seed}'
                while not (path/'training_summary.json').exists():time.sleep(1)
                for epoch in [0,12,24,36,48]:
                    problem=checkpoint_problem(target,path,strategy,epoch)
                    result=qualify_gp_posterior(problem,path/f'query_{epoch:02d}_GP_reference',
                        seed=noise+seed*100+epoch*10007)
                    s=result['summary'];records.append({'noise':noise,'design_seed':seed,'strategy':strategy,'query':epoch,
                        'status':s['status'],'ESS':s['ESS'],'n':s['n'],'python_CPU_seconds':s['python_cpu_seconds'],
                        'source':str(path/f'query_{epoch:02d}_GP_reference/gp_reference_summary.json')})
                    save_json(HERE/'GP_validation_progress.json',records)
                    print('GP milestone',noise,seed,strategy,epoch,s['status'],s['ESS'],flush=True)
