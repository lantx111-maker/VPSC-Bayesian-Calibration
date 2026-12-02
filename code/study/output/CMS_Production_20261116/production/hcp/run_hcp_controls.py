"""Execute the paired HCP active-learning control matrix, retaining every GP."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from hcp_inference import load_target
from production_common import train_strategy,save_json
from production_hcp import save_events


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=1)
    p.add_argument('--wait-for',type=Path)
    p.add_argument('--noise-seeds',type=int,nargs='+',default=[20261116,20261117])
    p.add_argument('--design-seeds',type=int,nargs='+',default=[17,29,43,61,89])
    args=p.parse_args();records=[];begun=time.perf_counter()
    if args.wait_for:
        while not args.wait_for.exists():time.sleep(.5)
    for noise in args.noise_seeds:
        for seed in args.design_seeds:
            for strategy in ['conditional','density','joint','space_filling']:
                path=HERE/'full'/str(noise)/'training'/f'{strategy}_{seed}'
                if (path/'training_summary.json').exists():
                    report=json.loads((path/'training_summary.json').read_text())
                    if report['active_complete_histories']!=48:raise RuntimeError('Existing incomplete training cannot be silently skipped')
                    print('retained completed control',noise,seed,strategy,flush=True)
                else:
                    target=load_target(noise);path.mkdir(parents=True,exist_ok=True)
                    try:
                        _,report=train_strategy(target,path,strategy,seed=seed,pilot=52,active=48,
                            posterior_states=32,surrogate_steps=160,candidate_count=64,workers=args.workers)
                    finally:save_events(target,path/'native_events.json.gz')
                records.append({'observation_seed':noise,'design_seed':seed,'strategy':strategy,
                    'cost':report['cost'],'python_cpu_seconds':report['python_cpu_seconds'],
                    'wall_seconds':report['wall_seconds'],'source':str(path/'training_summary.json')})
                save_json(HERE/'control_matrix_progress.json',{'completed':len(records),'requested':len(args.noise_seeds)*len(args.design_seeds)*4,
                    'wall_seconds':time.perf_counter()-begun,'records':records})
                print('completed control',noise,seed,strategy,flush=True)
