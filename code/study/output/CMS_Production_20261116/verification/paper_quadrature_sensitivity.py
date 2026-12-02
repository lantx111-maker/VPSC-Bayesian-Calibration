"""Read-only posthoc quadrature audit. No native evaluations or new queries."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr,multivariate_t

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
sys.path.insert(0,str(REPO/'VPSC-GUI-main/src'))
from vpsc_opt.campaign import ActiveProblem,posterior_cloud,select_query
from vpsc_opt.diagnostics import log_risk,query_decrement
from vpsc_opt.gp import BlockGP
from vpsc_opt.likelihood import GaussianObservation
from vpsc_opt.solver import VPSCRunner


def forbidden_native(*args,**kwargs):
    raise AssertionError('Native evaluation is forbidden in this read-only audit')


VPSCRunner.evaluate=forbidden_native
SOURCES={}
ALIAS_PATH=ROOT/'verification/quadrature_sensitivity/cache_metadata_aliases.json'
ALIASES=json.loads(ALIAS_PATH.read_text())


def tracked(path):
    path=Path(path)
    if path.is_relative_to(REPO):
        relative=path.relative_to(REPO).as_posix()
    elif path.is_relative_to(ALIASES['original_workspace_prefix']):
        relative=path.relative_to(ALIASES['original_workspace_prefix']).as_posix()
    else:
        relative=None
    if relative in ALIASES['copies']:
        entry=ALIASES['copies'][relative]
        path=ROOT/entry['relative_copy']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['source_sha256']
    elif '/native_cache/' in path.as_posix():
        raise AssertionError('Unarchived native timing metadata would be read: '+str(path))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    key=str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
    if key in SOURCES:assert SOURCES[key]==digest,(key,'source changed')
    SOURCES[key]=digest
    return path


def js(path):return json.loads(tracked(path).read_text())


def gz(path):
    with gzip.open(tracked(path),'rt') as stream:return json.load(stream)


def problem_for(material,epoch):
    if material=='fcc':
        base=ROOT/'production/fcc/noise_20261116';folder=base/'design_17/conditional'
    elif material=='bcc':
        base=ROOT/'production/bcc/observation_20261116';folder=ROOT/'production/bcc/designs_20261116/seed17_conditional'
    else:
        base=ROOT/'production/hcp/full/20261116';folder=base/'training/conditional_17'
    case=js(base/'case.json');manifest=js(base/'observation_manifest.json')
    with np.load(tracked(base/'observations.npz')) as obs:
        observation=GaussianObservation(obs['values'],obs['covariance'])
    slices={name:slice(*bounds) for name,bounds in manifest['slices'].items()}
    gps={}
    for task in case['tasks']:
        if task['role']!='calibration':continue
        path=folder/f'query_{epoch:02d}_{task["name"]}_gp.npz'
        with np.load(tracked(path)) as a:
            gp=BlockGP(length_scale=a['length_scale'],nugget=float(a['nugget'])).fit(
                a['x'],a['y'],output_cov=a['output_covariance'],optimise=False)
            np.testing.assert_array_equal(gp.mean,a['mean'])
        gps[task['name']]=gp
    problem=ActiveProblem(case,observation,gps,slices)
    queries=js(folder/'acquisition.json')
    assert not queries[epoch]['exploration']
    return problem,base,folder,queries


def reconstruct_costs(material,problem,base,folder,queries,epoch):
    costs={t['name']:[] for t in problem.tasks}
    def add_receipt(path,task):
        d=js(path);costs[task].append(float(d.get('creation_wall_seconds',d['wall_seconds'])))
    if material=='fcc':
        requests=gz(folder/'reconstructed_native_requests.json.gz')
        for request in requests[:2*16+epoch]:add_receipt(request['receipt_path'],request['task']['name'])
        manifest=js(base/'observation_manifest.json')
        keyer=VPSCRunner.__new__(VPSCRunner)
        keyer.case=problem.case;keyer.adapter_hash=manifest['adapter_sha256']
        keyer.executable_hash=manifest['executable_sha256'];keyer.templates=manifest['templates_sha256']
        for task in problem.tasks:
            key=keyer.cache_key(problem.case['truth'],task)
            add_receipt(ROOT/'production/fcc/native_cache'/(key+'.json'),task['name'])
    else:
        events=gz(folder/'native_events.json.gz')
        count=queries[epoch-1]['cost_snapshot']['history_requests']
        for event in events[:count]:
            duration=event.get('historical_wall_seconds',event['wall_seconds'])
            if duration>0:costs[event['task']].append(float(duration))
        if material=='bcc':
            for request in gz(folder/'native_requests.json.gz'):
                if request['phase']=='observation_generation':
                    add_receipt(Path(request['run_dir'])/'receipt.json',request['task']['name'])
    medians={name:float(np.median(values)) if values else 1. for name,values in costs.items()}
    recorded=queries[epoch]
    assert medians[recorded['task']]==recorded['estimated_cost']
    return medians,{k:len(v) for k,v in costs.items()}


def reconstruct_candidates(problem,epoch,steps):
    z,proposal,modes,diag=posterior_cloud(problem,17+epoch,steps=steps,states=32)
    rng=np.random.default_rng(17);dimension=problem.space.d
    for _ in range(epoch):
        rng.choice(32,32,replace=True);rng.integers(4,size=13)
        rng.multivariate_normal(np.zeros(dimension),np.eye(dimension),size=13)
    posterior=z[rng.choice(len(z),32,replace=True)]
    local=np.clip(modes[rng.integers(len(modes),size=13)]+rng.multivariate_normal(
        np.zeros(dimension),proposal*4,size=13),0,1)
    local=np.asarray([point for point in local if problem.space.valid(point)]).reshape(-1,dimension)
    assert len(local)==13
    candidates=np.vstack([posterior,local,problem.space.design(19,17+1000+epoch)])
    assert candidates.shape==(64,dimension)
    return z,candidates,diag


def log_batch(problem,z):
    prediction=problem.predictions(z)[:,0]
    residual=problem.observation.values-prediction
    logp=-.5*np.einsum('ni,ij,nj->n',residual,problem.observation.precision,residual)+problem.observation.normalisation
    logp[~np.asarray([problem.space.valid(v) for v in z])]=-np.inf
    return logp


def importance_population(material,problem,folder,epoch):
    if material=='hcp':
        where=folder/f'query_{epoch:02d}_GP_reference'
        summary=js(where/'gp_reference_summary.json')
        assert summary['status']=='complete' and summary['ESS']>=400
        path=tracked(where/'gp_reference_population.npz')
        proposal=js(where/'frozen_gp_proposal.json')
        with np.load(path) as a:z=a['z'];lp=a['logp'];lq=a['logq'];saved=a['weights']
        ids=np.flatnonzero(saved>0)[::max(1,int(np.count_nonzero(saved)/50))]
        np.testing.assert_allclose(log_batch(problem,z[ids]),lp[ids],rtol=0,atol=2e-9)
        source_scope='Independent frozen GP-only importance population at this checkpoint'
    else:
        where=ROOT/('production/fcc/noise_20261116/continuous_reference' if material=='fcc' else 'production/bcc/reference_20261116')
        js(where/'reference_summary.json')
        path=tracked(where/'reference_population.npz')
        proposal=js(where/'frozen_reference_proposal.json')
        with np.load(path) as a:z=a['z'];lq=a['logq']
        lp=log_batch(problem,z)
        saved=None
        source_scope='Retrospective GP-mean reweighting of the independent known native-reference proposal; never fed to actual acquisition'
    lw=lp-lq;w=np.exp(lw-logsumexp(lw));ess=float(1/(w@w))
    if saved is not None:np.testing.assert_allclose(w,saved,rtol=1e-12,atol=1e-14)
    n=len(z);halves=[]
    for selection in [slice(0,n//2),slice(n//2,n)]:
        a=lw[selection];weights=np.exp(a-logsumexp(a))
        halves.append({'ESS':float(1/(weights@weights)),'logZ':float(logsumexp(a)-np.log(len(a)))})
    qualified=ess>=400 and min(h['ESS'] for h in halves)>=400/3 and abs(halves[0]['logZ']-halves[1]['logZ'])<.2
    assert qualified,(material,ess,halves)
    ids=np.unique(np.linspace(0,len(z)-1,min(128,len(z)),dtype=int))
    mixing=np.asarray(proposal['weights'],float);mixing=mixing/mixing.sum()
    uniform=float(proposal['uniform_weight']);terms=[]
    for mass,mean,covariance in zip(mixing,proposal['means'],proposal['covariances']):
        terms.append(np.log1p(-uniform)+np.log(mass)+multivariate_t.logpdf(
            z[ids],loc=mean,shape=covariance,df=proposal['df']))
    terms.append(np.where(np.all((z[ids]>=0)&(z[ids]<=1),axis=1),np.log(uniform),-np.inf))
    logq_difference=float(np.max(abs(logsumexp(np.asarray(terms),axis=0)-lq[ids])))
    assert logq_difference<2e-9
    return z,w,{'source':str(path.relative_to(ROOT)),'scope':source_scope,'N':n,'ESS':ess,'halves':halves,
                'known_proposal_logq_SciPy_probe_count':len(ids),'known_proposal_logq_SciPy_max_abs_difference':logq_difference,
                'GP_importance_qualified':True,'actual_campaign_changed':False}


def scores(problem,z,candidates,costs):
    p=np.full(len(z),1/len(z));covariance,gradients=problem.log_covariance(z)
    summaries=problem.summaries(z,p)
    risk=log_risk(covariance,p)
    moment=sum(s['omega']*float(np.trace(s['W']@(s['psi'].T@(p[:,None]*covariance*p[None,:])@s['psi']))) for s in summaries)
    result=[]
    for task in problem.tasks:
        gp=problem.gps[task['name']];b=gradients[task['name']];cross=gp.scalar_covariance(z,candidates)
        for i,q in enumerate(candidates):
            v=gp.query_variance(q);h=cross[:,i,None]*(b@gp.B)
            dr,_=query_decrement(h,v,p)
            dm=0.
            for s in summaries:
                _,delta=query_decrement(h,v,p,s['psi'])
                dm+=s['omega']*float(np.trace(s['W']@delta))
            result.append((dr/max(risk,1e-12)+dm/max(moment,1e-12))/costs[task['name']])
    chosen=select_query(problem,z,p,candidates,costs,summaries,gradients,covariance,beta=1.,explore=False)
    flat=int(np.argmax(result));task_index,candidate_index=divmod(flat,len(candidates))
    assert problem.tasks[task_index]['name']==chosen['task']
    np.testing.assert_array_equal(candidates[candidate_index],chosen['z'])
    np.testing.assert_allclose(result[flat],chosen['score'],rtol=2e-13,atol=2e-13)
    return np.asarray(result),float(risk),float(moment),summaries,chosen


def summary_information(summaries):
    answer={}
    for s in summaries:
        eig,basis=np.linalg.eigh(s['information']);tol=1e-8*max(1.,eig[-1])
        selected=eig<=max(1.,eig[0])+tol;weak=basis[:,selected]
        answer[s['name']]={'information':s['information'].tolist(),'eigenvalues':eig.tolist(),
            'weak_rank':int(np.count_nonzero(selected)),'weak_projector':(weak@weak.T).tolist(),'weight':float(s['omega'])}
    return answer


def comparison(values,reference,chosen,candidates,tasks,information,original_information):
    selected=int(np.argmax(values));original_selected=int(np.argmax(reference));task,candidate=divmod(selected,len(candidates))
    before=set(np.argsort(reference)[-10:]);after=set(np.argsort(values)[-10:])
    changes={}
    for group,current in information.items():
        old=original_information[group]
        changes[group]={'old_weak_rank':old['weak_rank'],'new_weak_rank':current['weak_rank'],
            'projector_Frobenius_difference':float(np.linalg.norm(np.asarray(current['weak_projector'])-np.asarray(old['weak_projector']))),
            'old_min_eigenvalue':old['eigenvalues'][0],'new_min_eigenvalue':current['eigenvalues'][0]}
    return {'selected_task':tasks[task]['name'],'candidate_index':candidate,'selected_z':candidates[candidate].tolist(),
        'selected_flat_index':selected,'original_choice_retained':bool(selected==original_selected),
        'original_choice_rank':int(np.count_nonzero(values>values[original_selected])+1),
        'original_choice_score_over_best':float(values[original_selected]/values[selected]),
        'top10_overlap':len(before&after),'Spearman_rank_correlation':float(spearmanr(reference,values).statistic),
        'weak_information_changes':changes}


def main():
    started=time.perf_counter();cpu=time.process_time()
    destination=ROOT/'verification/quadrature_sensitivity';destination.mkdir(exist_ok=True)
    tracked(ALIAS_PATH);tracked(Path(__file__))
    result={'status':'running','native_calls':0,'raw_native_cache_reads':0,
      'timing_metadata_capsule_files':len(ALIASES['copies']),
      'scope':'Posthoc fixed candidate/task-cost quadrature comparison; no learning campaign or retained sampler was changed',
      'counts':'Original32 local GP-chain states vs10 independent32-draw and3 independent128-draw resamples from qualified GP importance populations',
      'cases':{}}
    for case_index,(material,epoch,steps) in enumerate([('fcc',6,140),('bcc',12,160),('hcp',36,160)]):
        problem,base,folder,queries=problem_for(material,epoch)
        costs,cost_counts=reconstruct_costs(material,problem,base,folder,queries,epoch)
        original_z,candidates,diag=reconstruct_candidates(problem,epoch,steps)
        original,risk,moment,summaries,choice=scores(problem,original_z,candidates,costs)
        recorded=queries[epoch]
        assert choice['task']==recorded['task']
        np.testing.assert_allclose(choice['z'],recorded['z'],rtol=0,atol=2e-10)
        np.testing.assert_allclose(choice['score'],recorded['score'],rtol=2e-8,atol=1e-10)
        np.testing.assert_allclose(risk,recorded['risk'],rtol=2e-8,atol=1e-10)
        np.testing.assert_allclose(moment,recorded['moment_risk'],rtol=2e-8,atol=1e-10)
        information=summary_information(summaries)
        population,weights,population_info=importance_population(material,problem,folder,epoch)
        item={'epoch_before_query':epoch,'query':epoch+1,'original_cloud_diagnostics':diag,'frozen_task_costs_seconds':costs,
          'timing_records_per_task':cost_counts,'original_choice':{'task':choice['task'],'z':choice['z'].tolist(),'score':float(choice['score']),
          'risk':risk,'moment_risk':moment,'recorded_score_absolute_difference':abs(float(choice['score'])-recorded['score'])},
          'original_information':information,'GP_importance_population':population_info,'resamples':[]}
        arrays={'original_z':original_z,'candidates':candidates,'original_scores':original}
        for n,repeats in [(32,10),(128,3)]:
            for repeat in range(repeats):
                seed=2026111700+10000*case_index+100*n+repeat
                ids=np.random.default_rng(seed).choice(len(population),size=n,p=weights)
                z=population[ids]
                values,new_risk,new_moment,new_summaries,new_choice=scores(problem,z,candidates,costs)
                new_info=summary_information(new_summaries)
                record={'states':n,'repeat':repeat,'seed':seed,'risk':new_risk,'risk_over_original':new_risk/risk,
                  'moment_risk':new_moment,'moment_over_original':new_moment/moment,'information':new_info,
                  **comparison(values,original,new_choice,candidates,problem.tasks,new_info,information)}
                item['resamples'].append(record)
                arrays[f'IS{n}_repeat{repeat}_indices']=ids;arrays[f'IS{n}_repeat{repeat}_scores']=values
                print(material,'IS',n,repeat,'risk',new_risk,'choice',record['selected_task'],record['candidate_index'],
                      'original_rank',record['original_choice_rank'],flush=True)
        array_path=destination/(material+'_fixed_candidate_scores.npz');np.savez_compressed(array_path,**arrays)
        item['saved_score_arrays']=str(array_path.relative_to(ROOT))
        item['saved_score_arrays_sha256']=hashlib.sha256(array_path.read_bytes()).hexdigest()
        result['cases'][material]=item
        (destination/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,digest in SOURCES.items():
        path=REPO/name if not Path(name).is_absolute() else Path(name)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,(name,'changed during audit')
    for name in ['campaign.py','diagnostics.py','gp.py','space.py','likelihood.py','cases.py']:
        tracked(REPO/'VPSC-GUI-main/src/vpsc_opt'/name)
    result.update(status='complete',source_sha256=SOURCES,wall_seconds=time.perf_counter()-started,
                  Python_CPU_seconds=time.process_time()-cpu)
    (destination/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Completed3-case fixed-pool GP quadrature sensitivity audit; native calls0',flush=True)


if __name__=='__main__':main()
