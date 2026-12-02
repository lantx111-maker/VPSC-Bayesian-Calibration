"""Independent native reference for the sigma12-generated/assumed8 target.

The previous reweighting shortcut was insufficient. This validation reference
uses its own data-only native pilots and fresh frozen-proposal batches. It is
not a dependency of AL, GP proposals or any retained deployment sampler.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from bcc_case import HERE,EXE,config
from run_bcc import fit_native_proposal
from production_common import (NativeTarget,StudentMixture,adapt_importance_proposal,
                              importance_reference,weighted_summary,save_json)


def run():
    directory=HERE/'reference_sigma12_assumed8';directory.mkdir(exist_ok=True)
    summary_path=directory/'reference_summary.json'
    if summary_path.exists() and json.loads(summary_path.read_text())['status']=='complete':return
    values=np.load(HERE/'mismatch_20261116'/'mismatch_population.npz')['sigma12_assumed8_observation']
    base=np.load(HERE/'observation_20261116'/'observations.npz');manifest=json.loads((HERE/'observation_20261116'/'observation_manifest.json').read_text())
    observations={'values':values,'covariance':base['covariance'],'slices':manifest['slices']}
    target=NativeTarget(config()['case'],EXE,HERE/'native_cache',observation_seed=20261119,observations=observations)
    target.save_observation(directory);event0=len(target.runner.events);cpu0=time.process_time();wall0=time.perf_counter()
    warm=directory/'original_proposal_warmup.json'
    if warm.exists():
        warmup=json.loads(warm.read_text());proposal=StudentMixture.from_dict(warmup['proposal'])
    else:proposal,warmup=fit_native_proposal(target,2026111901,starts=3,max_nfev=18,outdir=directory)
    adapted=directory/'adapted_proposal.json'
    if adapted.exists():proposal=StudentMixture.from_dict(json.loads(adapted.read_text()))
    else:
        before=len(target.runner.events)
        proposal,pilots=adapt_importance_proposal(target,proposal,2026111902,populations=3,population_size=512,workers=4,outdir=directory)
        save_json(adapted,proposal.serialise());save_json(directory/'adaptation_cost.json',target.cost_snapshot(before))
    reference=importance_reference(target,proposal,directory,seed=2026111903,batch_size=2048,min_ess=400,batches=2,workers=4,max_batches=16)
    s=weighted_summary(reference['z'],reference['weights']);lo=target.space.lower;width=target.space.upper-lo
    physical={'parameter_names':target.space.names,'mean':lo+s['mean']*width,'sd':np.sqrt(np.diag(s['covariance']))*width,
        'quantiles':lo+s['quantiles']*width,'generating_value_posthoc':target.case['truth']}
    save_json(directory/'robustness_summary.json',{'qualified':reference['summary']['status']=='complete','reference':reference['summary'],
        'physical_posterior':physical,'actual_generating_noise_amplitude_MPa':12.,'assumed_noise_amplitude_MPa':8.,
        'data_noise_seed':20261119,'source_data':str(HERE/'mismatch_20261116'/'mismatch_population.npz'),
        'native_dimension':6,'physics_or_prior_changed':False,'used_for_main_design_or_sampling':False,
        'cost_this_invocation':target.cost_snapshot(event0),'python_cpu_seconds':time.process_time()-cpu0,'wall_seconds':time.perf_counter()-wall0,
        'scope':'Posthoc virtual robustness validation, using a separately fitted original-likelihood continuous reference. No experimental validation claimed.'})
    target.save_events(directory/'all_native_events.json.gz',event0)


if __name__=='__main__':run()
