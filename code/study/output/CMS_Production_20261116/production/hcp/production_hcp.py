"""Entry points for the formal continuous original-likelihood HCP12 study."""
from pathlib import Path
import argparse
import copy
import gzip
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from hcp_inference import (load_target,LogitStudentMixture,original_warmup,adapt_logit,
                           pilot_problem)
from production_common import (save_json,importance_reference,train_strategy,corrected_chains,
                               posterior_metrics,weighted_summary)
from vpsc_opt.campaign import ActiveProblem
from vpsc_opt.gp import BlockGP
import numpy as np


def experiment(args):
    return HERE/('stress_only' if args.stress_only else 'full')/str(args.observation_seed)


def proposal_from(path):
    data=json.loads(Path(path).read_text())
    if data.get('kind')=='voce_feature_student_uniform':
        from hcp_feature_proposal import VoceFeatureMixture
        return VoceFeatureMixture.from_dict(data)
    return LogitStudentMixture.from_dict(data)


def save_events(target,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',encoding='utf-8') as out:json.dump(target.runner.events,out)
    with gzip.open(path.with_name(path.name.replace('events','requests')),'wt',encoding='utf-8') as out:json.dump(target.requests,out)
    save_json(path.with_name(path.name.replace('_events.json.gz','_native_selections.json')),target.runner.selections)


def load_reference(where):
    a=np.load(Path(where)/'reference_population.npz');summary=json.loads((Path(where)/'reference_summary.json').read_text())
    if summary['status']!='complete':raise RuntimeError('Unaccepted reference')
    return {k:a[k] for k in ['z','logp','logq','weights']}|{'summary':summary}


def load_problem(target,where):
    where=Path(where);summary=json.loads((where/'training_summary.json').read_text());gps={}
    for task in target.tasks:
        a=np.load(where/f'query_48_{task["name"]}_gp.npz')
        gps[task['name']]=BlockGP(length_scale=a['length_scale'],nugget=float(a['nugget'])).fit(
            a['x'],a['y'],output_cov=a['output_covariance'],optimise=False)
    case=copy.deepcopy(target.case);case['groups']=summary['groups']
    return ActiveProblem(case,target.obs,gps,target.slices)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['warmup','refine','native_scale','reference','resume_reference','train','sample','metrics','ablate'])
    p.add_argument('--observation-seed',type=int,default=20261116)
    p.add_argument('--stress-only',action='store_true')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--strategy',choices=['conditional','density','joint','space_filling'],default='conditional')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--mode',choices=['da','mh'],default='da')
    p.add_argument('--screen',choices=['marginal','mean'],default='marginal')
    p.add_argument('--max-nfev',type=int,default=12)
    p.add_argument('--populations',type=int,default=2)
    p.add_argument('--population-size',type=int,default=384)
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--batch-steps',type=int,default=600)
    p.add_argument('--max-extensions',type=int,default=32)
    p.add_argument('--sampler-seed-offset',type=int,default=0)
    p.add_argument('--max-reference-batches',type=int,default=64)
    p.add_argument('--independence-only',action='store_true')
    p.add_argument('--rw-space',choices=['auto','unit','feature'],default='auto')
    p.add_argument('--resource-handoff-reference',type=Path)
    p.add_argument('--wait-for',type=Path)
    args=p.parse_args()
    if args.wait_for:
        while not args.wait_for.exists():time.sleep(.5)
    where=experiment(args);where.mkdir(parents=True,exist_ok=True)
    target=load_target(args.observation_seed,args.stress_only)
    target.save_observation(where)
    target.runner.save_protocol(where/'native_hierarchy.json')
    try:
        if args.phase=='warmup':
            basepath=where/'inference_warmup/base_proposal.json'
            if basepath.exists():proposal=proposal_from(basepath)
            else:
                proposal,report=original_warmup(target,where/'inference_warmup',seed=713+args.observation_seed,
                    starts=2,max_nfev=args.max_nfev,workers=args.workers)
                save_json(basepath,proposal.serialise())
            proposal,adaptation=adapt_logit(target,proposal,where/'inference_warmup/adaptation',
                seed=991+args.observation_seed,populations=args.populations,
                population_size=args.population_size,workers=args.workers)
            save_json(where/'inference_warmup/frozen_inference_proposal.json',proposal.serialise())
        elif args.phase=='refine':
            frozen=where/'inference_warmup/frozen_inference_proposal.json'
            previous=where/'inference_warmup/frozen_inference_proposal_v1.json'
            if not previous.exists():previous.write_bytes(frozen.read_bytes())
            proposal=proposal_from(previous)
            proposal,adaptation=adapt_logit(target,proposal,where/'inference_warmup/refinement_v2',
                seed=87123+args.observation_seed,populations=args.populations,
                population_size=args.population_size,workers=args.workers)
            save_json(where/'inference_warmup/frozen_inference_proposal_v2.json',proposal.serialise())
            save_json(frozen,proposal.serialise())
        elif args.phase=='native_scale':
            proposal=proposal_from(where/'inference_warmup/base_proposal_native_scale_v3.json')
            proposal,adaptation=adapt_logit(target,proposal,where/'inference_warmup/native_scale_v3',
                seed=128713+args.observation_seed,populations=args.populations,
                population_size=args.population_size,workers=args.workers)
            save_json(where/'inference_warmup/frozen_inference_proposal_v3.json',proposal.serialise())
            save_json(where/'inference_warmup/frozen_inference_proposal.json',proposal.serialise())
        elif args.phase=='reference':
            # Reference refinement is a distinct, independently seeded cost.
            # Its covariance is not supplied to any inference method.
            inference_proposal=where/'inference_warmup/frozen_inference_proposal.json'
            base=proposal_from(inference_proposal if inference_proposal.exists() else where/'inference_warmup/base_proposal.json')
            if base.serialise().get('kind')=='voce_feature_student_uniform':
                from hcp_feature_proposal import adapt_features
                proposal,adaptation=adapt_features(target,base,where/'reference/adaptation',
                    seed=3921+args.observation_seed,populations=args.populations,
                    population_size=args.population_size,workers=args.workers,purpose='reference')
            else:
                proposal,adaptation=adapt_logit(target,base,where/'reference/adaptation',
                    seed=3921+args.observation_seed,populations=args.populations,
                    population_size=args.population_size,workers=args.workers)
            reference=importance_reference(target,proposal,where/'reference/frozen',
                seed=63917+args.observation_seed,batch_size=args.batch_size,min_ess=400,batches=2,
                workers=args.workers,max_batches=20)
            base_target=target.base if args.stress_only else target
            vectors=np.full((len(reference['z']),len(base_target.obs.values)),np.nan)
            for i,z in enumerate(reference['z']):
                if target.space.valid(z):vectors[i]=base_target.predict(z)[0]
            np.savez_compressed(where/'reference/frozen/native_calibration_vectors.npz',
                z=reference['z'],full_native_vectors=vectors,valid=np.isfinite(reference['logp']))
        elif args.phase=='resume_reference':
            # Preserve the exact proposal fixed before the first final batch;
            # no new adaptation is performed and old independent rows remain.
            proposal=proposal_from(where/'reference/frozen/frozen_reference_proposal.json')
            reference=importance_reference(target,proposal,where/'reference/frozen',
                seed=63917+args.observation_seed,batch_size=args.batch_size,min_ess=400,batches=2,
                workers=args.workers,max_batches=args.max_reference_batches)
            base_target=target.base if args.stress_only else target
            vectors=np.full((len(reference['z']),len(base_target.obs.values)),np.nan)
            for i,z in enumerate(reference['z']):
                if target.space.valid(z):vectors[i]=base_target.predict(z)[0]
            np.savez_compressed(where/'reference/frozen/native_calibration_vectors.npz',
                z=reference['z'],full_native_vectors=vectors,valid=np.isfinite(reference['logp']))
        elif args.phase=='train':
            refpath=where/'reference/frozen/reference_summary.json'
            reference=load_reference(where/'reference/frozen') if refpath.exists() and json.loads(refpath.read_text())['status']=='complete' else None
            train_strategy(target,where/'training'/f'{args.strategy}_{args.seed}',strategy=args.strategy,
                seed=args.seed,pilot=52,active=48,posterior_states=32,surrogate_steps=160,
                candidate_count=64,workers=args.workers,reference=reference)
        elif args.phase=='sample':
            # Deployment q/covariance are sealed before retained sampling.
            problem=load_problem(target,where/'training'/f'{args.strategy}_{args.seed}')
            proposal=proposal_from(where/'inference_warmup/frozen_inference_proposal.json')
            rw_space=args.rw_space
            decision=where/'inference_warmup/sampling_kernel_decision.json'
            if rw_space=='auto':rw_space=json.loads(decision.read_text())['selected'] if decision.exists() else 'unit'
            if not args.independence_only and rw_space=='feature':
                from hcp_feature_walk import corrected_feature_chains
                rw=np.load(where/'inference_warmup/frozen_RW_covariances.npz')['feature']
                corrected_feature_chains(target,problem,proposal,where/'sampling'/f'{args.strategy}_{args.seed}_{args.mode}_{args.screen}',
                    seed=71983+args.observation_seed+args.sampler_seed_offset,mode=args.mode,screen_kind=args.screen,
                    batch_steps=args.batch_steps,burn=300,max_extensions=args.max_extensions,workers=args.workers,
                    rw_covariance=rw,independence_probability=.5,resource_handoff_reference=args.resource_handoff_reference)
            else:
                rw=None if args.independence_only else np.load(where/'inference_warmup/native_covariance_repair_v3.npz')['rw_proposal_covariance']
                corrected_chains(target,problem,proposal,where/'sampling'/f'{args.strategy}_{args.seed}_{args.mode}_{args.screen}',
                    seed=71983+args.observation_seed+args.sampler_seed_offset,mode=args.mode,screen_kind=args.screen,
                    batch_steps=args.batch_steps,burn=300,max_extensions=args.max_extensions,workers=args.workers,
                    rw_covariance=rw,independence_probability=1. if args.independence_only else .5)
        elif args.phase=='metrics':
            reference=load_reference(where/'reference/frozen')
            results=[]
            for strategy in ['conditional','density','joint','space_filling']:
                for seed in [17,29,43,61,89]:
                    path=where/'training'/f'{strategy}_{seed}'
                    if not (path/'training_summary.json').exists():continue
                    problem=load_problem(target,path);metrics=posterior_metrics(problem,reference)
                    save_json(path/'final_reference_metrics.json',metrics)
                    results.append({'strategy':strategy,'seed':seed,'metrics':metrics})
            save_json(where/'control_metrics.json',results)
        elif args.phase=='ablate':
            # Reweight full-history native states for stress-only evidence when
            # overlap is demonstrably adequate; no new physical histories.
            from hcp_inference import StressOnlyTarget
            full_reference=load_reference(HERE/'full'/str(args.observation_seed)/'reference/frozen')
            stress=StressOnlyTarget(target) if not args.stress_only else target
            logp=stress.batch(full_reference['z'],args.workers)
            from production_common import importance_weights
            w,ess,logZ=importance_weights(logp,full_reference['logq'])
            np.savez_compressed(where/'stress_reweighting.npz',z=full_reference['z'],weights=w,logp=logp,
                                logq=full_reference['logq'])
            save_json(where/'stress_reweighting.json',{'ESS':ess,'logZ':logZ,
                'accepted_as_reference':False,'scope':'Overlap diagnostic only; independent stress-only reference required unless frozen-batch stability and ESS criteria pass',
                'summary':weighted_summary(full_reference['z'],w)})
    finally:
        save_events(target,where/f'{args.phase}_{args.strategy}_{args.seed}_{args.mode}_events.json.gz')
        save_json(where/f'{args.phase}_{args.strategy}_{args.seed}_{args.mode}_cost.json',target.cost_snapshot())


if __name__=='__main__':main()
