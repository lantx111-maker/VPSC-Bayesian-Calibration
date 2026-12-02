#!/usr/bin/env python3
"""Final GP-only proposal: neither native warmup nor reference inputs."""
from run_fcc import *
from production_common import build_gp_proposal


def run(seed):
    base=HERE/f'noise_{seed}';a=np.load(base/'observations.npz');m=json.loads((base/'observation_manifest.json').read_text())
    observation=GaussianObservation(a['values'],a['covariance']);slices={name:slice(*limits) for name,limits in m['slices'].items()}
    case=config()['case'];gps={}
    for task in [t for t in case['tasks'] if t['role']=='calibration']:
        g=np.load(base/f'design_17/conditional/query_12_{task["name"]}_gp.npz')
        gps[task['name']]=BlockGP(length_scale=g['length_scale'],nugget=float(g['nugget'])).fit(g['x'],g['y'],output_cov=g['output_covariance'],optimise=False)
    problem=ActiveProblem(case,observation,gps,slices)
    proposal,report=build_gp_proposal(problem,base/'final_GP_only_proposal',seed=seed+70403,centres=256,pilot_size=8192,
                                     final_population=65536,pilot_populations=3,starts=8)
    print(seed,'GPqESSfraction',report['GP_proposal_validation_ESS_fraction'],'maxp/qZ',report['GP_proposal_validation_max_p_over_qZ'],
          'logZdiff',report['GP_validation_logZ_difference'],'CPU',report['python_cpu_seconds'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--noise',type=int,default=20261116);args=a.parse_args();run(args.noise)
