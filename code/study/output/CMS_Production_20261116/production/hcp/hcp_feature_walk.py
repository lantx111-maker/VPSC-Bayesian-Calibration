"""Case-local original-target MH/DA with a frozen Voce-feature random walk."""
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import json


def feature_walk_log_ratio(transform,current,candidate):
    return float(transform.log_jacobian(current)[0]-transform.log_jacobian(candidate)[0])


def da_log_acceptance(exact_current,exact_new,screen_current,screen_new,log_reverse_minus_forward):
    return min(0.,screen_new-screen_current+log_reverse_minus_forward)+min(0.,exact_new-exact_current+screen_current-screen_new)


def feature_mixture_sample(exact,screen,proposal,initial,steps=1000,seed=1,mode='da',state=None,
                           rw_covariance=None,independence_probability=.5):
    """Choose I or symmetric feature-Gaussian component independently of state.

    I uses its known original-unit density ratio. A feature-space random walk
    has original-unit reverse/forward ratio |J_T(old)|/|J_T(new)|. Its ratio
    enters stage1; the usual original-minus-screen stage2 is unchanged.
    """
    if mode not in ('mh','da'):raise ValueError(mode)
    if rw_covariance is None and independence_probability<1:raise ValueError('Frozen feature covariance required')
    if not 0<=independence_probability<=1:raise ValueError('Kernel probability outside [0,1]')
    rng=np.random.default_rng(seed);current=np.asarray(initial,float).copy()
    root=None if rw_covariance is None else np.linalg.cholesky(rw_covariance)
    if state is None:logp=float(exact(current));logscreen=float(screen(current)) if mode=='da' else 0.
    else:logp=state['logp'];logscreen=state['logscreen']
    logq=float(proposal.logpdf(current)[0]);samples=[];logs=[];accepted=stage1=0;calls=int(state is None)
    proposals=proposal.sample(steps,rng);logqs=proposal.logpdf(proposals)
    if independence_probability==1:component=np.zeros(steps,dtype=np.int8)
    elif independence_probability==0:component=np.ones(steps,dtype=np.int8)
    else:component=(rng.random(steps)>=independence_probability).astype(np.int8)
    lp_proposed=np.full(steps,np.nan);screen_proposed=np.full(steps,np.nan)
    passed=np.zeros(steps,bool);taken=np.zeros(steps,bool);ratios=np.zeros(steps);feature_proposals=np.full((steps,len(current)),np.nan)
    for i in range(steps):
        if component[i]==1:
            feature=proposal.transform(current)[0]+root@rng.normal(size=len(current))
            candidate=proposal.inverse(feature)[0];proposals[i]=candidate;feature_proposals[i]=feature
            logqs[i]=proposal.logpdf(candidate)[0]
            valid=np.all((candidate>=0)&(candidate<=1))
            ratio=feature_walk_log_ratio(proposal,current,candidate) if valid else 0.
        else:
            candidate=proposals[i];ratio=logq-logqs[i]
        ratios[i]=ratio
        screen_new=float(screen(candidate)) if mode=='da' else 0.
        screen_proposed[i]=screen_new
        loga=min(0.,screen_new-logscreen+ratio) if mode=='da' else 0.
        if np.isfinite(screen_new) and np.log(rng.random())<loga:
            stage1+=1;newlogp=float(exact(candidate));calls+=1;lp_proposed[i]=newlogp;passed[i]=True
            loga2=min(0.,newlogp-logp+logscreen-screen_new) if mode=='da' else min(0.,newlogp-logp+ratio)
            if np.isfinite(newlogp) and np.log(rng.random())<loga2:
                current=candidate.copy();logp=newlogp;logscreen=screen_new;logq=float(logqs[i]);accepted+=1;taken[i]=True
        samples.append(current.copy());logs.append(logp)
    return {'samples':np.asarray(samples),'log_density':np.asarray(logs),'accepted':accepted,'stage1_accepted':stage1,
        'exact_calls':calls,'iterations':steps,'state':{'logp':logp,'logscreen':logscreen},
        'proposal_trace':{'proposed_z':proposals,'proposed_logq':logqs,'proposed_screen':screen_proposed,
            'proposed_logp':lp_proposed,'stage1_passed':passed,'accepted':taken,'component':component,
            'proposed_feature_coordinates':feature_proposals,'component_log_q_reverse_minus_forward':ratios}}


def corrected_feature_chains(target,problem,proposal,outdir,seed=2026111602,mode='da',batch_steps=600,burn=300,
                             max_extensions=32,screen_kind='marginal',workers=4,rw_covariance=None,
                             independence_probability=.5,resource_handoff_reference=None):
    from production_common import save_json,marginal_screen,diagnostic_summaries
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);started=time.perf_counter();cpu=time.process_time();event0=len(target.runner.events)
    target.phase='corrected_sampling_'+mode+'_frozen_feature_RW'
    frozen=proposal.serialise();frozen['transition_kernel']={'independence_probability':independence_probability,
        'feature_RW_covariance':rw_covariance,'RW_ratio':'log|J_T(current)|-log|J_T(proposed)|',
        'mixture':'fixed state-independent choice of reversible independence and Voce-feature Gaussian components'}
    screen=(lambda z:marginal_screen(problem,z)) if screen_kind=='marginal' else problem.loglike
    if (outdir/'chains.npz').exists():
        previous=json.loads((outdir/'sampling_summary.json').read_text());old=np.load(outdir/'chains.npz')
        original_frozen=json.loads((outdir/'frozen_sampling_proposal.json').read_text())
        for key in ['means','covariances','weights','lower','upper','fixed_theta1']:
            if not np.allclose(np.asarray(original_frozen[key]),np.asarray(frozen[key]),rtol=0,atol=1e-13):raise RuntimeError('Frozen proposal changed on resume')
        for key in ['gamma','df','uniform_weight']:
            if original_frozen[key]!=frozen[key]:raise RuntimeError('Frozen proposal scalar changed on resume')
        if previous['mode']!=mode or previous['seed']!=seed or previous['screen']!=(screen_kind if mode=='da' else None):raise RuntimeError('Retained kernel identity changed on resume')
        if previous['burn_per_chain']!=burn or previous['steps_per_chain']%batch_steps:raise RuntimeError('Retained batch/burn layout changed on resume')
        if original_frozen['transition_kernel']['independence_probability']!=independence_probability:raise RuntimeError('Frozen component probability changed on resume')
        if not np.allclose(original_frozen['transition_kernel']['feature_RW_covariance'],rw_covariance,rtol=0,atol=1e-13):raise RuntimeError('Frozen RW changed on resume')
        if previous['diagnostics']['converged']:return old['unit_chains'][:,burn:],previous
        starts=previous['initial_states'];oldz=old['unit_chains'];oldlp=old['log_density']
        chains=[[oldz[j]] for j in range(4)];logs=[[oldlp[j]] for j in range(4)]
        states=[{'logp':oldlp[j,-1],'logscreen':float(screen(oldz[j,-1])) if mode=='da' else 0.} for j in range(4)]
        stats=previous['stats'];first_extension=oldz.shape[1]//batch_steps
        prior_phases=previous.get('execution_phases',[{'index':1,'cost':previous['cost'],'wall_seconds':previous['wall_seconds'],'python_cpu_seconds':previous['python_cpu_seconds']}])
    else:
        save_json(outdir/'frozen_sampling_proposal.json',frozen)
        rng=np.random.default_rng(seed);starts=[]
        while len(starts)<4:
            starts.extend([z for z in proposal.sample(16,rng) if target.space.valid(z)][:4-len(starts)])
        chains=[[] for _ in range(4)];logs=[[] for _ in range(4)];states=[None]*4;stats=[];first_extension=0;prior_phases=[]
    phase_index=len(prior_phases)+1
    for extension in range(first_extension,max_extensions):
        def one(j):
            initial=starts[j] if not chains[j] else chains[j][-1][-1]
            return feature_mixture_sample(target.exact,screen,proposal,initial,steps=batch_steps,
                seed=seed+j*100000+extension*7919,mode=mode,state=states[j],rw_covariance=rw_covariance,
                independence_probability=independence_probability)
        with ThreadPoolExecutor(max_workers=workers) as pool:result=list(pool.map(one,range(4)))
        for j,r in enumerate(result):
            chains[j].append(r['samples']);logs[j].append(r['log_density']);states[j]=r['state']
            np.savez_compressed(outdir/f'proposal_trace_chain_{j+1}_extension_{extension+1:02d}.npz',**r['proposal_trace'])
            stats.append({'chain':j+1,'extension':extension+1,**{k:v for k,v in r.items() if k not in ('samples','log_density','state','proposal_trace')}})
        z=np.array([np.concatenate(c) for c in chains]);lp=np.array([np.concatenate(c) for c in logs]);post=z[:,burn:]
        diag=diagnostic_summaries(problem,post)
        np.savez_compressed(outdir/'chains.npz',unit_chains=z,log_density=lp,burn=np.array(burn),physical_samples=target.space.physical(post.reshape(-1,target.space.d)))
        report={'mode':mode,'screen':screen_kind if mode=='da' else None,
            'screen_formula':('GP predictive Gaussian with Sigma_obs+K_GP' if screen_kind=='marginal' else 'GP mean Gaussian observation likelihood') if mode=='da' else None,
            'proposal':'fixed50/50independence and conditional-Voce-feature Gaussian random walk; stage1 uses each exact proposal ratio; stage2 original-minus-screen',
            'RW_coordinate_space':'conditional finite-shear Voce features','independence_probability':independence_probability,
            'feature_RW_covariance':rw_covariance,'seed':seed,'burn_per_chain':burn,'steps_per_chain':z.shape[1],
            'diagnostics':diag,'stats':stats,'exact_calls':sum(s['exact_calls'] for s in stats),
            'acceptance':sum(s['accepted'] for s in stats)/(4*z.shape[1]),
            'stage1_acceptance':sum(s['stage1_accepted'] for s in stats)/(4*z.shape[1]),
            'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-started,'python_cpu_seconds':time.process_time()-cpu,
            'initial_states':starts,'proposal_unchanged_after_burn':True,'source':'case-local feature-coordinate kernel; shared coordinate and mechanism diagnostics unchanged'}
        phase={'index':phase_index,'workers':workers,'start_steps_per_chain':first_extension*batch_steps,'end_steps_per_chain':z.shape[1],
               'cost':target.cost_snapshot(event0),'wall_seconds':time.perf_counter()-started,'python_cpu_seconds':time.process_time()-cpu}
        phases=prior_phases+[phase];report['execution_phases']=phases
        report['wall_seconds']=sum(p['wall_seconds'] for p in phases);report['python_cpu_seconds']=sum(p['python_cpu_seconds'] for p in phases)
        keys=set(k for p in phases for k in p['cost']);combined={}
        for key in keys:
            values=[p['cost'].get(key,0) for p in phases]
            combined[key]=all(values) if all(isinstance(v,bool) for v in values) else sum(values)
        report['cost']=combined
        handoff=False
        if resource_handoff_reference and not diag['converged']:
            path=Path(resource_handoff_reference)
            if path.exists():handoff=json.loads(path.read_text()).get('status')=='complete'
        report['resource_handoff']=handoff
        report['status']='qualified' if diag['converged'] else 'worker_handoff' if handoff else 'extending'
        save_json(outdir/'sampling_summary.json',report);target.save_events(outdir/f'native_events_phase_{phase_index:02d}.json.gz',event0)
        print(f'HCP12 {mode} featureRW n={z.shape[1]} Rhat={diag["rhat_max"]:.4f} ESS={diag["ess_min"]:.1f}',flush=True)
        if diag['converged']:return post,report
        if handoff:return post,report
    raise RuntimeError('Feature-coordinate corrected chains remain unqualified: '+str(outdir))
