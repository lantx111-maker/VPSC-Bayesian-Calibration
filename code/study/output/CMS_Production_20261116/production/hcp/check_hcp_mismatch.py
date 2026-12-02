"""One fixed-original-model texture mismatch posterior, plus coverage checks."""
from pathlib import Path
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from auxiliary_hcp_references import native_feature_proposal
from hcp_feature_proposal import adapt_features
from refine_hcp_deployment import mixture_from_own_states
from reweight_hcp_references import check_frozen_reweighting
from production_hcp import proposal_from,save_events
from production_common import importance_reference,importance_weights,weighted_summary,save_json
from vpsc_opt.likelihood import GaussianObservation
from export_hcp import csv_file


def main():
    source=HERE/'full/20261116/reference/frozen';physical=np.load(source/'native_calibration_vectors.npz')
    original=np.load(source/'reference_population.npz');w=original['weights'];valid=w>0;w0=w[valid]/w[valid].sum()
    native=physical['full_native_vectors'][valid];predictive=weighted_summary(native,w0)
    rows=[];target=load_target();where=HERE/'mismatch/texture_kappa20';where.mkdir(parents=True,exist_ok=True)
    for label in ['texture_kappa20','refined128_120']:
        a=np.load(HERE/f'resolution/20261116/mismatch_observations_{label}.npz')
        t=load_target();t.obs=GaussianObservation(a['values'],a['covariance']);t.L=np.linalg.cholesky(t.obs.covariance);t.generating_responses=a['generating'];t._logs={}
        out=HERE/'mismatch'/label;out.mkdir(parents=True,exist_ok=True);report=check_frozen_reweighting(source,t,out,kind='fixed_original_model_'+label)
        for task in t.tasks:
            sl=t.slices[task['path']]
            for j,value in enumerate(a['generating'][sl]):
                k=sl.start+j;scale=20. if j<21 else 1.
                rows.append({'variant_truth':label,'calibration_task':task['name'],'response_index':j,
                    'observable':'stress_MPa' if j<21 else 'texture' if j<30 else 'PTR','generating_value':value*scale,
                    'nominal_original_posterior_q025':predictive['quantiles'][0,k]*scale,
                    'nominal_original_posterior_q975':predictive['quantiles'][2,k]*scale,
                    'within_nominal_original_latent95':bool(predictive['quantiles'][0,k]<=value<=predictive['quantiles'][2,k]),
                    'scope':'alternate native generating history versus nominal qualified posterior; descriptive single-case coverage',
                    'mismatch_reweighting_ESS':report['ess'],'mismatch_reweighting_qualified':report['status']=='complete'})
    csv_file(HERE/'fixed_model_mismatch_coverage.csv',rows)
    # Select one already-promised independent mismatch posterior. Its forward
    # family, texture, grain count, increments, free coefficients and prior are
    # exactly the nominal64/60 model. Only the synthetic observed values differ.
    a=np.load(HERE/'resolution/20261116/mismatch_observations_texture_kappa20.npz')
    target.obs=GaussianObservation(a['values'],a['covariance']);target.L=np.linalg.cholesky(target.obs.covariance)
    target.generating_responses=a['generating'];target._logs={};target.save_observation(where)
    summary=where/'reference/frozen/reference_summary.json'
    if summary.exists() and json.loads(summary.read_text()).get('status')=='complete':return
    wall=time.perf_counter();cpu=time.process_time()
    try:
        out=where/'reference/own_adaptive_training';final=out/'known_final_proposal.json'
        frozen=where/'reference/frozen/frozen_reference_proposal.json'
        if frozen.exists():proposal=proposal_from(frozen)
        elif final.exists():proposal=proposal_from(final)
        else:
            base=native_feature_proposal(target,out/'native_fits',20261116+91217,4)
            proposal,records=adapt_features(target,base,out/'populations',seed=20261116+3912,populations=3,population_size=1024,workers=4,purpose='reference')
            last=np.load(out/'populations/adaptive_03.npz');ww,e,lz=importance_weights(last['logp'],last['logq'])
            proposal=mixture_from_own_states(proposal,last['z'],ww,retained_weight=.35,clusters=6)
            save_json(final,proposal.serialise());save_json(out/'provenance.json',{'role':'reference-only fixed-model mismatch posterior; never fed to proposed method',
                'mismatch_truth':'64grains,kappa20; fittedmodel64grains,kappa25','all12originalcoefficients_free':True,'theta1_fixed':True})
        reference=importance_reference(target,proposal,where/'reference/frozen',seed=20261116+782291,batch_size=1024,min_ess=400,batches=2,workers=4,max_batches=256)
        vectors=np.full((len(reference['z']),132),np.nan)
        for i,z in enumerate(reference['z']):
            if target.space.valid(z):vectors[i]=target.predict(z)[0]
        np.savez_compressed(where/'reference/frozen/native_calibration_vectors.npz',z=reference['z'],full_native_vectors=vectors,
            valid=np.isfinite(reference['logp']))
        s=weighted_summary(target.space.physical(reference['z'])*20.,reference['weights']);truth=np.asarray(target.case['truth'])*20.
        csv_file(HERE/'fixed_model_mismatch_physical_parameters.csv',[{'parameter':name,'unit':'MPa','mean':s['mean'][j],
            'q025':s['quantiles'][0,j],'q975':s['quantiles'][2,j],'prescribed_physical_input':truth[j],
            'input_within95':bool(s['quantiles'][0,j]<=truth[j]<=s['quantiles'][2,j]),'qualified_reference_ESS':reference['summary']['ess'],
            'scope':'single controlled mismatch case; interval coverage is descriptive, not a repeated-experiment coverage probability'} for j,name in enumerate(target.space.names)])
    finally:
        n=1
        while (where/f'mismatch_phase_{n:02d}_events.json.gz').exists():n+=1
        save_events(target,where/f'mismatch_phase_{n:02d}_events.json.gz')
        save_json(where/f'mismatch_phase_{n:02d}_cost.json',{'cost':target.cost_snapshot(),'wall_seconds':time.perf_counter()-wall,
            'python_cpu_seconds':time.process_time()-cpu,'purpose':'separate reference/model-mismatch validation, not inference acceleration'})


if __name__=='__main__':main()
