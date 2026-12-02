#!/usr/bin/env python3
"""Final community protocol: frozen GP-only q, fresh original-target histories.

No native LS/EM/I-only development artifact is an input to this protocol.
Direct original-likelihood MH and DA share exactly the same learned q/kernel.
"""
from run_fcc import *


def run(seed,mode):
    base=HERE/f'noise_{seed}';out=base/f'corrected_{mode}'
    completed=out/'sampling_summary.json'
    if completed.exists() and json.loads(completed.read_text())['diagnostics']['converged']:return
    startup_cpu=time.process_time();startup_wall=time.perf_counter()
    a=np.load(base/'observations.npz');manifest=json.loads((base/'observation_manifest.json').read_text())
    observations={'values':a['values'],'covariance':a['covariance'],'slices':manifest['slices']}
    # Each mode has its own fresh native cache. It cannot read development,
    # reference, warmup, or the other mode's histories.
    target=NativeTarget(config()['case'],EXE,out/'native_cache',observation_seed=seed,observations=observations)
    problem=load_problem(target,base/'design_17/conditional')
    qpath=base/'final_GP_only_proposal/gp_proposal_summary.json';qreport=json.loads(qpath.read_text())
    proposal=StudentMixture.from_dict(qreport['proposal'])
    information=qreport.get('conditional_information')
    if information:
        problem.summaries=lambda z,p:[{'name':name,'information':np.asarray(matrix)} for name,matrix in information.items()]
    load_cpu=time.process_time()-startup_cpu
    protocol={'dependencies':[str(base/'observations.npz'),str(base/'design_17/conditional/training_summary.json'),str(qpath)],
              'q_source':'own frozen GP-only posterior mixture; no native LS/EM/reference coordinates/covariance',
              'proposal_summary_sha256':digest_file(qpath),'fresh_mode_cache':str(out/'native_cache'),
              'method_label':'two-stage original-corrected DA' if mode=='da' else 'direct original-likelihood MH with same learned proposal',
              'independence_probability':.5,'rw_covariance':qreport['rw_covariance'],
              'GP_training_and_proposal_build_charged_to_both_methods':True,
              'loading_python_CPU_seconds':load_cpu,'loading_wall_seconds_shared_machine':time.perf_counter()-startup_wall}
    save_json(out/'final_protocol_dependencies.json',protocol)
    posterior,report=corrected_chains(target,problem,proposal,out,seed=seed+92002,mode=mode,batch_steps=600,burn=200,
          max_extensions=30,workers=4,screen_kind='marginal',rw_covariance=np.asarray(qreport['rw_covariance']),independence_probability=.5)
    # Reference use starts only after sampling is complete and is validation.
    validation_cpu=time.process_time();ref=load_reference(base/'continuous_reference')
    s=weighted_summary(posterior.reshape(-1,3),np.ones(posterior.shape[0]*posterior.shape[1]))
    ns=weighted_summary(ref['z'],ref['weights']);sd=np.sqrt(np.diag(ns['covariance']))
    comparison={'summary':s,'mean_standardised':(s['mean']-ns['mean'])/sd,
       'covariance_standardised_frobenius':np.linalg.norm((s['covariance']-ns['covariance'])/sd[:,None]/sd[None,:]),
       'quantile_standardised':(s['quantiles']-ns['quantiles'])/sd,
       'reference_validation_python_CPU_seconds':time.process_time()-validation_cpu,
       'sampling':report,'protocol':protocol}
    save_json(out/'comparison_to_reference.json',comparison)
    print(seed,mode,'FINAL original target qualified',report['diagnostics']['rhat_max'],report['diagnostics']['ess_min'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--noise',type=int,default=20261116);a.add_argument('--mode',choices=['da','mh'],required=True);args=a.parse_args();run(args.noise,args.mode)
