"""Improve a deployment proposal using its own unqualified native warmup only.

The independent validation/reference populations are never read here. The
previous corrected trajectory is discarded as warmup; a fresh retained chain
starts after this proposal, coordinate map, and walk covariance are frozen.
"""
from pathlib import Path
import json
import shutil
import time
import numpy as np
from refit_hcp_reference import weighted_gaussian_components
from hcp_feature_proposal import VoceFeatureMixture
from production_common import importance_weights,save_json


def mixture_from_own_states(base,z,weights,retained_weight=.20,clusters=8):
    valid=np.all((z>=0)&(z<=1),axis=1)&np.isfinite(weights)&(weights>0)
    feature=base.transform(z[valid]);weights=np.asarray(weights)[valid];weights/=weights.sum()
    probability,means,covariances=weighted_gaussian_components(feature,weights,clusters=clusters,seed=196)
    return VoceFeatureMixture(base.lower.ravel(),base.upper.ravel(),base.theta1,
        np.r_[(1-retained_weight)*probability,retained_weight*base.weights],np.vstack([means,base.means]),
        np.concatenate([covariances*1.15,base.covariances]),gamma=base.gamma,df=7,uniform_weight=.05)


def maybe_refine_deployment(target,where,chain_path,workers=4):
    from production_hcp import proposal_from,save_events
    where=Path(where);warmup=where/'inference_warmup';out=warmup/'own_chain_mixture_v5'
    frozen=warmup/'frozen_inference_proposal_v5.json'
    if frozen.exists():return False
    summary=chain_path/'sampling_summary.json'
    if not summary.exists() or json.loads(summary.read_text())['diagnostics']['converged']:return False
    previous=json.loads(summary.read_text())
    if previous['steps_per_chain']<600:return False
    archive=where/'sampling_warmup'/chain_path.name
    archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists():raise RuntimeError('Deployment warmup archive already exists; inspect unfinished refinement')
    shutil.move(str(chain_path),archive)
    a=np.load(archive/'chains.npz');burn=previous['burn_per_chain'];z=a['unit_chains'][:,burn:].reshape(-1,12)
    base=proposal_from(warmup/'frozen_inference_proposal.json');proposal=mixture_from_own_states(base,z,np.ones(len(z)))
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'source_provenance.json',{'source_unqualified_own_chains':str(archive),
        'source_proposal':str(warmup/'frozen_inference_proposal_v4.json'),'source_steps_per_chain':previous['steps_per_chain'],
        'source_Rhat':previous['diagnostics']['rhat_max'],'source_ESS':previous['diagnostics']['ess_min'],
        'source_statistical_role':'discarded own original-likelihood warmup, used for proposal only',
        'native_reference_or_generating_coordinates_used':False,'retained_sampling_starts_fresh_after_freeze':True,
        'previous_cost_charged_to_final_deployment_startup':True})
    save_json(out/'initial_proposal.json',proposal.serialise())
    start=len(target.runner.events);cpu=time.process_time();wall=time.perf_counter();records=[]
    target.phase='own_original_chain_mixture_refinement_v5'
    for epoch in range(2):
        rng=np.random.default_rng(20269113+epoch*104729);draw=proposal.sample(768,rng);lp=target.batch(draw,workers);lq=proposal.logpdf(draw)
        np.savez_compressed(out/f'pilot_{epoch+1:02d}.npz',z=draw,logp=lp,logq=lq)
        w,ess,lz=importance_weights(lp,lq)
        records.append({'population':epoch+1,'n':len(draw),'ESS':ess,'logZ':lz,'valid_fraction':float(np.isfinite(lp).mean()),
            'max_weight':float(w.max()),'proposal_before':proposal.serialise()})
        # The second population is an independent original-data validation of
        # the final known q. It is excluded from all retained integration.
        if epoch==0:proposal=mixture_from_own_states(proposal,draw,w,retained_weight=.35,clusters=6)
        save_json(out/'pilot_diagnostics.json',records)
        print('own chain mixture pilot',epoch+1,'ESS',ess,'logZ',lz,flush=True)
    save_json(frozen,proposal.serialise());save_json(warmup/'frozen_inference_proposal.json',proposal.serialise())
    save_json(out/'refinement_cost.json',{'cost':target.cost_snapshot(start),'python_cpu_seconds':time.process_time()-cpu,
        'wall_seconds':time.perf_counter()-wall,'old_chain_cost_additional_dependency':previous['cost'],
        'cold_cost_policy':'Union unique native request/creation identities with old warmup, pilots, AL and retained sampling; do not sum duplicates',
        'second_population_is_retained_posterior':False,'final_proposal_immutable_during_retained_sampling':True})
    save_events(target,out/'native_events.json.gz')
    return True
