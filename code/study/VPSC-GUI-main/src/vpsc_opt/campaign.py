"""Task-level active Bayesian inference and original-solver prediction.

This is a numerical research workflow. A successful execution does not imply
finite-chain convergence, mesh/orientation convergence or experimental validity.
"""
from pathlib import Path
import time
import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.optimize import minimize
from .cases import parameter_space
from .diagnostics import (conditional_information, weak_summary, log_risk,
                          query_decrement, chain_diagnostics)
from .gp import BlockGP
from .inference import metropolis, delayed_acceptance
from .likelihood import GaussianObservation, history_covariance, mixture_loglike
from .solver import VPSCRunner, write_json
from .space import finite_difference


class ActiveProblem:
    def __init__(self, case, observation, gps, slices):
        self.case = case; self.observation = observation; self.gps = gps; self.slices = slices
        self.space = parameter_space(case)
        self.tasks = [t for t in case['tasks'] if t['role']=='calibration']
        self.weights = np.asarray(case['texture_weights'])
        self.task_lookup = {(t['texture_id'],t['path']):t for t in self.tasks}
        for k in range(len(self.weights)):
            for path in slices:
                if (k,path) not in self.task_lookup:
                    raise ValueError("Every specimen texture requires all calibration paths")

    def predictions(self, z):
        z = np.atleast_2d(z)
        result = np.zeros((len(z),len(self.weights),len(self.observation.values)))
        for t in self.tasks:
            result[:,t['texture_id'],self.slices[t['path']]] = self.gps[t['name']].predict(z)
        return result

    def loglike(self, z, return_responsibility=False):
        if not self.space.valid(z):
            return (-np.inf,np.zeros(len(self.weights))) if return_responsibility else -np.inf
        result = mixture_loglike(self.observation,self.predictions(z)[0],self.weights)
        return result if return_responsibility else result[0]

    def log_covariance(self, z):
        predictions = self.predictions(z)
        gradients = np.zeros_like(predictions)
        for i,pred in enumerate(predictions):
            _,rho = mixture_loglike(self.observation,pred,self.weights)
            for k in range(len(self.weights)):
                gradients[i,k] = rho[k]*self.observation.gradient(pred[k])
        covariance = np.zeros((len(z),len(z))); task_gradients = {}
        for t in self.tasks:
            gp = self.gps[t['name']]
            b = gradients[:,t['texture_id'],self.slices[t['path']]]
            task_gradients[t['name']] = b
            covariance += gp.scalar_covariance(z,z)*(b@gp.B@b.T)
        return covariance,task_gradients

    def audit_risk(self, z, p, linear_cov, draws=32, seed=0):
        if len(self.weights)==1:
            mean = np.zeros(len(z)); covariance = linear_cov.copy()
            for t in self.tasks:
                gp = self.gps[t['name']]; s = self.slices[t['path']]
                precision = self.observation.precision[s,s]
                c = gp.scalar_covariance(z,z); pb = precision@gp.B
                mean -= .5*np.diag(c)*np.trace(pb)
                for u in self.tasks:
                    ugp = self.gps[u['name']]; us = self.slices[u['path']]
                    uc = ugp.scalar_covariance(z,z)
                    covariance += .5*c*uc*np.trace(self.observation.precision[s,us]@ugp.B@
                                                  self.observation.precision[us,s]@gp.B)
            return log_risk(covariance,p)+.5*float(p@(mean-p@mean)**2), 'quadratic Gaussian identity'
        rng = np.random.default_rng(seed); base = self.predictions(z)
        base_logs = np.array([mixture_loglike(self.observation,b,self.weights)[0] for b in base])
        perturbation = np.zeros((draws,len(z),len(self.weights),base.shape[-1]))
        for t in self.tasks:
            gp = self.gps[t['name']]; c = gp.scalar_covariance(z,z)
            eig,U = np.linalg.eigh((c+c.T)/2)
            lc = U*np.sqrt(np.maximum(eig,0))[None,:]
            lb = np.linalg.cholesky(gp.B)
            for j in range(draws):
                perturbation[j,:,t['texture_id'],self.slices[t['path']]] = lc@rng.normal(size=(len(z),len(gp.mean)))@lb.T
        risks = []
        for draw in perturbation:
            error = np.array([mixture_loglike(self.observation,b,self.weights)[0] for b in base+draw])-base_logs
            risks.append(.5*float(p@(error-p@error)**2))
        return float(np.mean(risks)), f'{draws} full-mixture GP draws; Monte Carlo audit'

    def summaries(self, z, p):
        information = {name:np.zeros((len(group),len(group))) for name,group in self.case['groups'].items() if group}
        ids = range(len(z))
        L = np.linalg.cholesky(self.observation.covariance)
        for i in ids:
            _,rho = self.loglike(z[i],return_responsibility=True)
            for k in range(len(self.weights)):
                def mean(v):
                    return self.predictions(v)[0,k]
                jac = finite_difference(mean,z[i])
                s = solve_triangular(L,jac,lower=True)
                for name,group in self.case['groups'].items():
                    if group:
                        information[name] += p[i]*rho[k]*conditional_information(s,group)
        result = []
        for name,g in information.items():
            psi,w,eigen = weak_summary(z,g,self.case['groups'][name],p)
            result.append({'name':name,'psi':psi,'W':w,'eigenvalues':eigen,'information':g,'raw_weight':1/(1+max(0.,eigen[0]))})
        total = sum(s['raw_weight'] for s in result)
        for s in result:
            s['omega'] = s['raw_weight']/total
        return result


def posterior_cloud(problem, seed=0, steps=300, states=64):
    space = problem.space; rng = np.random.default_rng(seed)
    training = np.vstack([gp.x for gp in problem.gps.values()])
    starts = np.vstack([training,space.design(16,seed)])
    scores = np.array([problem.loglike(z) for z in starts])
    starts = starts[np.argsort(scores)[-4:]]
    modes = []
    for start in starts:
        fit = minimize(lambda z:-problem.loglike(z) if space.valid(z) else 1e50,start,
                       method='L-BFGS-B',bounds=[(0.,1.)]*space.d,options={'maxiter':80,'ftol':1e-9})
        modes.append(fit.x if space.valid(fit.x) and np.isfinite(problem.loglike(fit.x)) else start)
    map_z = max(modes,key=problem.loglike)
    jac = finite_difference(lambda z:problem.predictions(z)[0,0],map_z)
    precision = jac.T@problem.observation.precision@jac+4*np.eye(space.d)
    covariance = np.linalg.inv(precision)
    proposal = covariance*(2.38**2/space.d)+np.eye(space.d)*1e-8
    chains = []
    for j,start in enumerate(modes):
        result = metropolis(problem.loglike,start,steps,proposal,seed=seed+100+j,prior_jump=.05,valid=space.valid)
        chains.append(result['samples'][steps//2:])
    pooled = np.concatenate(chains)
    ids = rng.choice(len(pooled),states,replace=states>len(pooled))
    return pooled[ids],proposal,np.array(modes),chain_diagnostics(np.array(chains))


def observation_covariance(case, response, task=None):
    task=task or {}
    grid=np.asarray(task.get('observation_strain',np.linspace(case['strain_min'],case['strain_end'],case['stress_samples'])))
    m = len(grid)
    sigma = history_covariance(grid,task.get('noise_MPa',case['stress_noise']*case['tau_ref_MPa'])/case['tau_ref_MPa'])
    rest = len(response)-m
    if rest:
        noise = []
        if 'texture' in case['observation_set']:
            noise.extend([case['texture_noise']]*(3*len(case['texture_strains'])))
        if 'twin' in case['observation_set']:
            noise.extend([case['twin_noise']]*len(case['texture_strains']))
        return block_diag(sigma,np.diag(np.array(noise)**2))
    return sigma


def select_query(problem, z, p, candidates, costs, summaries, gradients, covariance,
                 beta=1., centered=True, explore=False, prior_start=0):
    risk = log_risk(covariance,p,centered=centered)
    moment_risk = 0.
    for s in summaries:
        matrix = s['psi'].T@(p[:,None]*covariance*p[None,:])@s['psi']
        moment_risk += s['omega']*float(np.trace(s['W']@matrix))
    best = None
    for t in problem.tasks:
        gp = problem.gps[t['name']]; b = gradients[t['name']]
        cross = gp.scalar_covariance(z,candidates)
        for j,q in enumerate(candidates):
            if explore and j < prior_start:
                continue
            v = gp.query_variance(q)
            h = cross[:,j,None]*(b@gp.B)
            dr, _ = query_decrement(h,v,p,centered=centered)
            dm = 0.
            for s in summaries:
                _,delta = query_decrement(h,v,p,s['psi'])
                dm += s['omega']*float(np.trace(s['W']@delta))
            if explore:
                block = problem.slices[t['path']]
                score = float(np.trace(problem.observation.precision[block,block]@v))/costs[t['name']]
            else:
                score = (dr/max(risk,1e-12)+beta*dm/max(moment_risk,1e-12))/costs[t['name']]
            if best is None or score > best['score']:
                best = {'task':t['name'],'z':q.copy(),'score':score,'delta_risk':dr,'delta_moment':dm,
                        'risk':risk,'moment_risk':moment_risk,'exploration':bool(explore),'estimated_cost':costs[t['name']]}
    return best


def run_campaign(config, root, runner=None, progress=None):
    root = Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    if runner is None:
        from .validation import validate_config
        config=validate_config(config,require_executable=True)
    external=config.get('data_mode','synthetic')=='curves';curve_data={}
    if external:
        from .external import prepare_curve_inputs
        config,curve_data=prepare_curve_inputs(config)
    write_json(root/'config.json',config)
    from .solver import digest_file
    write_json(root/'source_manifest.json',{p.name:digest_file(p) for p in Path(__file__).parent.glob('*.py')})
    case = config['case']; space = parameter_space(case)
    if runner is None:
        runner=VPSCRunner(config['executable'],case,config.get('cache_directory',root/'runs'),config.get('solver_timeout',180))
    start_wall = time.perf_counter(); start_cpu = time.process_time()
    event_start = len(runner.events)
    def events():
        return runner.events[event_start:]
    def core_time():
        return time.process_time()-start_cpu+sum(e.get('charged_cpu_seconds',e.get('cpu_seconds',0)) for e in events())
    def emit(value):
        if progress:
            progress(value)
    seed = config.get('seed',20261115); rng = np.random.default_rng(seed)
    observation_seed = config.get('observation_seed',20261115)
    observation_rng = np.random.default_rng(observation_seed)
    tasks = [t for t in case['tasks'] if t['role']=='calibration']
    paths = list(dict.fromkeys(t['path'] for t in tasks))
    lookup = {(t['texture_id'],t['path']):t for t in tasks}
    generating_texture = config.get('generating_texture',0)
    responses = {}; slices = {}; covariance = []; offset = 0; observations = [];blocks={};forward_records=[]
    if external:
        data_root=root/'input_curves';data_root.mkdir(exist_ok=True)
        for path,curve in curve_data.items():
            filename=path+'_'+curve.metadata['source_sha256'][:12]+__import__('pathlib').Path(curve.metadata['file']).suffix
            (data_root/filename).write_bytes(curve.raw_bytes)
            write_json(data_root/(path+'_metadata.json'),curve.metadata)
    for path in paths:
        task=lookup[(generating_texture,path)]
        if external:
            response=curve_data[path].values/case['tau_ref_MPa']
        else:
            generated=runner.evaluate(case['truth'],task);response=generated['vector']
            if 'run_dir' in generated:forward_records.append({'task':task,'run_dir':generated['run_dir'],'kind':'synthetic-generating'})
        responses[path] = response
        cov = observation_covariance(case,response,task); covariance.append(cov)
        observed = response+observation_rng.multivariate_normal(np.zeros(len(response)),cov) if not external and config.get('observation_noise',True) else response.copy()
        observations.extend(observed); slices[path] = slice(offset,offset+len(response)); offset += len(response)
        blocks[path]={'start':slices[path].start,'stop':slices[path].stop,'strain':task.get('observation_strain',np.linspace(case['strain_min'],case['strain_end'],case['stress_samples']).tolist()),
                      'response_type':task.get('response_type','equivalent'),'stress_measure':task.get('stress_measure','cauchy'),'area_mm2':task.get('area_mm2')}
    obs = GaussianObservation(observations,block_diag(*covariance))
    np.savez_compressed(root/'observations.npz',values=obs.values,covariance=obs.covariance,
                        generating_responses=np.array([]) if external else np.concatenate(list(responses.values())))
    write_json(root/'observation_blocks.json',blocks)
    if config.get('calibration_method','bayesian')!='bayesian':
        from .point import run_point
        return run_point(config,root,runner,obs,slices,blocks,forward_records,start_wall,start_cpu,event_start,progress,curve_data)
    pilot = config.get('pilot',max(32,4*(space.d+1)))
    design = space.design(pilot,seed=seed)
    data = {}; gps = {}
    pilot_start = core_time()
    for task in tasks:
        name = task['name']; y = []
        for j,z in enumerate(design):
            y.append(runner.evaluate(space.physical(z),task)['vector'])
            if (j+1)%8==0:
                emit(f'pilot {name}: {j+1}/{pilot}')
        data[name] = [design.copy(),np.asarray(y)]
    pilot_cost = core_time()-pilot_start
    factor = config.get('budget_factor')
    budget = None if factor is None else factor*pilot_cost
    def estimated_cost(task_list):
        """Reserve whole evaluations using observed CPU costs, including reused receipts."""
        available = [e.get('historical_cpu_seconds',e.get('cpu_seconds',0.)) for e in events()]
        available = [x for x in available if x>0 and np.isfinite(x)]
        pooled = float(np.median(available)) if available else 1e-3
        total = 0.
        for task in task_list:
            costs = [e.get('historical_cpu_seconds',e.get('cpu_seconds',0.)) for e in events() if e['task']==task['name']]
            costs = [x for x in costs if x>0 and np.isfinite(x)]
            total += float(np.median(costs)) if costs else pooled
        return total
    phase_costs = {'observation_and_pilot_core_seconds':core_time()}
    def fit(name):
        gps[name] = BlockGP(independent_outputs=config.get('independent_outputs',False)).fit(
            *data[name],optimise=config.get('gp_optimise',True))
    for name in data:
        fit(name)
    acquisition = []
    active_budget=config.get('active',12)
    strategy=config.get('strategy','proposed')
    space_filling_design=(space.design(active_budget,seed+5000)
                          if strategy=='space_filling' and active_budget>0 else None)
    for epoch in range(active_budget):
        if budget is not None and core_time() >= .5*budget:
            break
        problem = ActiveProblem(case,obs,gps,slices)
        z,proposal,modes,cloud_diag = posterior_cloud(problem,seed+epoch,config.get('surrogate_steps',250),config.get('posterior_states',64))
        p = np.full(len(z),1/len(z)); k,b = problem.log_covariance(z)
        summaries = problem.summaries(z,p)
        audited,audit_kind = problem.audit_risk(z,p,k,seed=seed+epoch)
        linear = log_risk(k,p); relative = abs(audited-linear)/max(audited,1e-12)
        n = config.get('candidate_count',80); npart = n//2; nprior = max(1,int(.3*n)); nlocal = n-npart-nprior
        posterior_candidates = z[rng.choice(len(z),npart,replace=True)]
        local = modes[rng.integers(len(modes),size=nlocal)]+rng.multivariate_normal(np.zeros(space.d),proposal*4,size=nlocal)
        local = np.clip(local,0,1); local = np.array([a for a in local if space.valid(a)]).reshape(-1,space.d)
        # Put prior candidates last so the exploration mask cannot select posterior/local points.
        candidates = np.vstack([posterior_candidates,local,space.design(nprior,seed+1000+epoch)])
        completed = [e for e in events() if not e.get('failed')]
        timings = [e.get('historical_wall_seconds',e['wall_seconds']) for e in completed]
        timings = [v for v in timings if np.isfinite(v) and v>0]
        pooled = float(np.median(timings)) if timings else 1e-3
        costs = {}
        for task in tasks:
            timings = [e.get('historical_wall_seconds',e['wall_seconds']) for e in completed if e['task']==task['name']]
            timings = [v for v in timings if np.isfinite(v) and v>0]
            median = np.median(timings) if len(timings)>=3 else pooled
            costs[task['name']] = float((pooled if config.get('constant_cost') else median)+.01*pooled)
        if strategy=='space_filling':
            task = tasks[epoch%len(tasks)]
            chosen = {'task':task['name'],'z':space_filling_design[epoch],'score':0.,'exploration':True,'risk':linear}
        else:
            chosen = select_query(problem,z,p,candidates,costs,summaries,b,k,
                         beta=config.get('beta',1.) if strategy=='proposed' else 0.,
                         centered=not config.get('uncentered',False),
                         explore=(epoch+1)%5==0 or (relative>.2 and (epoch+1)%2==0),
                         prior_start=len(posterior_candidates)+len(local))
        task = next(t for t in tasks if t['name']==chosen['task'])
        vector = runner.evaluate(space.physical(chosen['z']),task)['vector']
        x,y = data[task['name']]
        data[task['name']] = [np.vstack([x,chosen['z']]),np.vstack([y,vector])]
        fit(task['name'])
        chosen.update(epoch=epoch+1,z=chosen['z'].tolist(),quadratic_risk=audited,audit_kind=audit_kind,
                      ranking_policy=('space-filling Latin hypercube' if strategy=='space_filling' else
                                      'variance-exploration' if chosen['exploration'] else
                                      ('mechanism-risk' if config.get('beta',1.)>0 and strategy=='proposed' else 'centred-risk')),
                      audit_relative_difference=relative,surrogate_chain_diagnostics=cloud_diag,
                      group_eigenvalues={s['name']:s['eigenvalues'].tolist() for s in summaries})
        acquisition.append(chosen); write_json(root/'acquisition.json',acquisition)
        emit(f'active {epoch+1}: {task["name"]}; linear risk={linear:.3g}, audited={audited:.3g}')
    phase_costs['training_and_active_core_seconds'] = core_time()
    problem = ActiveProblem(case,obs,gps,slices)
    cloud,proposal,modes,cloud_diagnostics = posterior_cloud(problem,seed+30000,
                  config.get('surrogate_steps',300),config.get('posterior_states',64))
    exact_cache = {}
    def exact(z, return_responsibility=False):
        if not space.valid(z):
            return (-np.inf,np.zeros(len(case['texture_weights']))) if return_responsibility else -np.inf
        key = np.asarray(z,dtype=np.float64).tobytes()
        if key not in exact_cache:
            pred = []
            for k in range(len(case['texture_weights'])):
                pred.append(np.concatenate([runner.evaluate(space.physical(z),lookup[(k,path)])['vector'] for path in paths]))
            exact_cache[key] = mixture_loglike(obs,np.array(pred),case['texture_weights'])
        return exact_cache[key] if return_responsibility else exact_cache[key][0]
    initialisation = None; warmup_start = core_time()
    if config.get('exact_initialisation_budget',0):
        if len(case['texture_weights'])!=1:
            raise ValueError('Exact least-squares initialisation requires a fixed single texture')
        from .baselines import optimise, _BudgetReached
        def warmup_residual(z):
            if budget is not None and core_time() >= .5*budget:
                raise _BudgetReached
            predictions = []
            for task in tasks:
                name = task['name']; vector = runner.evaluate(space.physical(z),task)['vector']
                predictions.extend(vector)
                x,y = data[name]
                if not np.any(np.all(x==z,axis=1)):
                    data[name] = [np.vstack([x,z]),np.vstack([y,vector])]
            return solve_triangular(np.linalg.cholesky(obs.covariance),obs.values-np.asarray(predictions),lower=True)
        if budget is None or core_time()<.5*budget:
            initialisation = optimise(space,warmup_residual,'least_squares',
                            budget=config['exact_initialisation_budget'],seed=seed+60000)
            write_json(root/'exact_initialisation.json',initialisation)
            for name in data:
                fit(name)
            problem = ActiveProblem(case,obs,gps,slices)
            cloud,proposal,modes,cloud_diagnostics = posterior_cloud(problem,seed+30001,
                      config.get('surrogate_steps',300),config.get('posterior_states',64))
            emit(f'exact warmup: {initialisation["objective_calls"]} objectives; best={initialisation["best_objective"]:.4g}')
    phase_costs['exact_initialisation_core_seconds'] = core_time()-warmup_start
    for name,gp in gps.items():
        np.savez_compressed(root/(name+'_frozen_gp.npz'),x=gp.x,y=data[name][1],length_scale=gp.length_scale,output_covariance=gp.B)
    likelihood_audit = []
    for index in np.linspace(0,len(cloud)-1,min(4,len(cloud)),dtype=int):
        if budget is not None and core_time()+estimated_cost(tasks)>.5*budget:
            break
        state = cloud[index]
        likelihood_audit.append({'z':state.tolist(),'log_exact':exact(state),'log_surrogate':problem.loglike(state)})
    correction_start = core_time(); chains = []; chain_stats = []
    phase_costs['training_including_freeze_and_audit_core_seconds'] = correction_start
    count = config.get('chains',4)
    initial_states = np.asarray(config.get('initial_states',space.design(count,seed+41000)),float)
    if initial_states.shape!=(count,space.d) or not all(space.valid(z) for z in initial_states):
        raise ValueError('Supply one admissible unit-coordinate initial state per corrected chain')
    # Broad local covariance floor, plus uniform prior jumps, preserves irreducibility.
    for j in range(count):
        remaining = None if budget is None else min(.4*budget-(core_time()-correction_start),.9*budget-core_time())
        if remaining is not None and remaining <= 0:
            break
        chain_start = core_time()
        stop_at = np.inf if remaining is None else chain_start+remaining/(count-j)
        if budget is not None and core_time()+estimated_cost(tasks)>=stop_at:
            break
        initial = initial_states[j]
        try:
            result = delayed_acceptance(exact, (lambda z:0.) if config.get('exact_mcmc') else problem.loglike,
                   initial,config.get('mcmc_steps',1000),proposal,seed+40000+j,
                   prior_jump=.05,valid=space.valid,stop=lambda:core_time()+estimated_cost(tasks)>=stop_at)
        except ValueError as exc:
            if 'No MCMC iterations' not in str(exc):
                raise
            break
        chains.append(result['samples']); chain_stats.append({k:v for k,v in result.items() if k not in ('samples','log_density')})
        emit(f'correction chain {j+1}/{count}: {result["iterations"]} steps, {result["stage2_accepted"]} accepted')
        np.savez_compressed(root/f'chain_{j+1}.npz',z=result['samples'],log_density=result['log_density'])
    phase_costs['correction_core_seconds'] = core_time()-correction_start
    if not chains:
        write_json(root/'incomplete.json',{'status':'insufficient correction budget','phase_costs':phase_costs,
                  'declared_core_budget':budget,'charged_core_seconds':core_time(),
                  'events':events()})
        raise RuntimeError(f'Insufficient original-solver correction budget; inspect {root}')
    length = min(len(x) for x in chains)
    requested_burn = config.get('burn',length//3)
    burn = requested_burn if length>requested_burn else length//2
    post = np.array([x[burn:length] for x in chains]); diag = chain_diagnostics(post)
    coordinate_diagnostics = dict(diag)
    flat = post.reshape(-1,space.d)
    subset = flat[np.linspace(0,len(flat)-1,min(16,len(flat)),dtype=int)]
    mechanism_diagnostics = {}
    for group in problem.summaries(subset,np.full(len(subset),1/len(subset))):
        psi,_,_ = weak_summary(flat,group['information'],case['groups'][group['name']],np.full(len(flat),1/len(flat)))
        mechanism_diagnostics[group['name']] = chain_diagnostics(psi.reshape(post.shape[0],post.shape[1],-1))
    all_diagnostics = [diag,*mechanism_diagnostics.values()]
    diag = dict(diag)
    diag['converged'] = all(d['converged'] for d in all_diagnostics)
    valid_rhats = [d['rhat_max'] for d in all_diagnostics if d['rhat_max'] is not None]
    diag['rhat_max'] = max(valid_rhats) if len(valid_rhats)==len(all_diagnostics) else None
    diag['ess_min'] = min(d['ess_min'] for d in all_diagnostics)
    if len(chains)<count or length<config.get('mcmc_steps',1000):
        diag['converged'] = False; diag['budget_limited'] = True
    if length<=requested_burn:
        diag['converged'] = False; diag['insufficient_burnin'] = True
    physical = space.physical(post.reshape(-1,space.d))
    mean = physical.mean(axis=0); interval = np.quantile(physical,[.025,.975],axis=0)
    saved_posterior={'unit_chains':post,'physical_samples':physical}
    if not external:saved_posterior['truth']=case['truth']
    np.savez_compressed(root/'posterior.npz',**saved_posterior)
    best_state=np.frombuffer(max(exact_cache,key=lambda key:exact_cache[key][0]),dtype=np.float64).copy()
    _,fit_weights=exact(best_state,return_responsibility=True)
    for path in paths:
        fitted_components=[]
        for k in range(len(case['texture_weights'])):
            component=lookup[(k,path)];fitted=runner.evaluate(space.physical(best_state),component)
            fitted_components.append(fitted['vector'])
            if 'run_dir' in fitted:forward_records.append({'task':component,'run_dir':fitted['run_dir'],'kind':'best-visited-calibration'})
        np.savez_compressed(root/(path+'_calibration_fit.npz'),strain=np.asarray(blocks[path]['strain']),
                            observed=obs.values[slices[path]],best_visited=fit_weights@np.asarray(fitted_components),unit_state=best_state,
                            texture_responsibilities=fit_weights)
    prediction_start = core_time(); prediction = {}; prediction_draws = config.get('prediction_draws',32)
    indices = rng.choice(post.shape[0]*post.shape[1],prediction_draws,replace=True)
    prediction_z = post.reshape(-1,space.d)[indices]
    for path in dict.fromkeys(t['path'] for t in case['tasks'] if t['role']=='prediction'):
        prediction_tasks = {t['texture_id']:t for t in case['tasks'] if t['path']==path and t['role']=='prediction'}
        if budget is not None and core_time()+estimated_cost(list(prediction_tasks.values()))>budget:
            break
        if external and path in curve_data:
            target={'vector':curve_data[path].values/case['tau_ref_MPa'],'strain':curve_data[path].strain}
        elif external:
            target={'strain':np.asarray(prediction_tasks[0].get('observation_strain',np.linspace(case['strain_min'],case['strain_end'],case['stress_samples'])))}
        else:
            target = runner.evaluate(case['truth'],prediction_tasks[generating_texture])
            if 'run_dir' in target:forward_records.append({'task':prediction_tasks[generating_texture],'run_dir':target['run_dir'],'kind':'synthetic-heldout-generating'})
        values = []; future = []
        for z in prediction_z:
            if budget is not None and (core_time()-prediction_start+estimated_cost(list(prediction_tasks.values())) >= .1*budget
                                      or core_time()+estimated_cost(tasks+list(prediction_tasks.values())) >= budget):
                break
            if config.get('prediction_specimen','same')=='same':
                _,rho = exact(z,return_responsibility=True)
            else:
                rho = case['texture_weights']
            k = rng.choice(len(case['texture_weights']),p=rho)
            predicted=runner.evaluate(space.physical(z),prediction_tasks[k]);value=predicted['vector']
            if 'run_dir' in predicted and not any(r['task']['name']==prediction_tasks[k]['name'] and r['kind']=='posterior-prediction' for r in forward_records):
                forward_records.append({'task':prediction_tasks[k],'run_dir':predicted['run_dir'],'kind':'posterior-prediction'})
            values.append(value)
            future.append(value+rng.multivariate_normal(np.zeros(len(value)),observation_covariance(case,value,prediction_tasks[k])))
        if values:
            values = np.array(values); q = np.quantile(values,[.025,.975],axis=0)
            center = values.mean(axis=0); reference = target.get('vector')
            lower,upper=np.quantile(future,[.025,.975],axis=0)
            reference_kind='none' if reference is None else ('observed_curve' if external else 'synthetic_latent')
            rmse = None if reference is None else float(np.sqrt(np.mean((center-reference)**2))/max(np.sqrt(np.mean(reference**2)),1e-12))
            prediction[path] = {'relative_rmse':rmse,'draws':len(values),'reference_kind':reference_kind,
                                'latent_pointwise_truth_coverage':None if external or reference is None else float(np.mean((reference>=q[0])&(reference<=q[1]))),
                                'measurement_pointwise_reference_coverage':None if not external or reference is None else float(np.mean((reference>=lower)&(reference<=upper))),
                                'specimen':config.get('prediction_specimen','same'),'definition':'pointwise 95% latent and measurement bands; not simultaneous coverage'}
            np.savez_compressed(root/(path+'_prediction.npz'),samples=values,truth=np.array([]) if external or reference is None else reference,
                        reference=np.array([]) if reference is None else reference,reference_kind=reference_kind,mean=center,latent_lower=q[0],latent_upper=q[1],
                        measurement_lower=lower,measurement_upper=upper,strain=target['strain'])
    phase_costs['prediction_core_seconds'] = core_time()-prediction_start
    ev = events(); cpu = core_time()
    summary = {'schema':1,'status':'executed numerical campaign; inspect convergence and resolution before scientific claims',
               'material':case['material'],'parameter_names':space.names,'parameter_count':space.d,
               'grains_by_task':{t['name']:t['grains'] for t in case['tasks']},'training_tasks':[t['name'] for t in tasks],
               'observation_set':case['observation_set'],'seed':seed,'pilot_per_task':pilot,'active_queries':len(acquisition),
               'observation_seed':observation_seed,
               'posterior_mean':mean.tolist(),'credible_interval_95':interval.tolist(),'truth':None if external else case['truth'],
               'data_mode':'curves' if external else 'synthetic',
               'truth_in_marginal_intervals':None if external else ((interval[0]<=case['truth'])&(interval[1]>=case['truth'])).tolist(),
               'diagnostics':diag,'surrogate_diagnostics':cloud_diagnostics,'chain_statistics':chain_stats,'actual_burn':burn,
               'coordinate_diagnostics':coordinate_diagnostics,'mechanism_summary_diagnostics':mechanism_diagnostics,
               'initial_unit_states':initial_states[:len(chains)].tolist(),'initial_state_policy':'declared states or independent prior Latin hypercube; no guarantee of all-mode coverage',
               'native_acceptance_policy':'normal TIME ELAPSED termination, no native convergence failure, finite full response, dense texture snapshots',
               'original_log_likelihood_audit':likelihood_audit,'prediction':prediction,'acquisition':acquisition,
               'exact_initialisation':None if initialisation is None else {k:v for k,v in initialisation.items() if k!='history'},
               'cost':{'core_seconds':cpu,'wall_seconds':time.perf_counter()-start_wall,
                       'python_cpu_seconds':time.process_time()-start_cpu,'solver_cpu_seconds':sum(e.get('cpu_seconds',0) for e in ev),
                       'solver_wall_seconds':sum(e['wall_seconds'] for e in ev),'original_solver_evaluations':sum(not e.get('cached') for e in ev),
                       'cached_requests':sum(e.get('cached',False) for e in ev),'failed_evaluations':sum(e.get('failed',False) for e in ev),
                       'pilot_core_seconds':pilot_cost,'budget_factor':factor,'declared_core_budget':budget,'phase_costs':phase_costs},
               'executable_sha256':getattr(runner,'executable_hash','analytic-test-function'),
               'interpretation':('Imported-curve calibration; fixed/free values and data conventions are recorded. Held-out predictions need independent data for validation.' if external else
                  'Synthetic recovery conditional on fixed VPSC model and ODF. No physical validation. Finite-chain target preservation does not establish convergence.')}
    from .platform import timing_summary
    summary['cost'].update(timing_summary(ev))
    summary['cost']['actual_core_seconds'] = time.process_time()-start_cpu+sum(e.get('cost_seconds',e.get('cpu_seconds',0)) for e in ev)
    summary['cost']['cache_creation_cost_recharged_seconds'] = sum(e.get('charged_cpu_seconds',0) for e in ev if e.get('cached'))
    summary['cost']['budget_overrun_seconds'] = 0. if budget is None else max(0.,cpu-budget)
    if budget is not None and cpu>budget:
        summary['diagnostics']['converged'] = False
        summary['diagnostics']['budget_exceeded'] = True
    summary['cost']['budget_enforcement'] = 'Checked between whole response/likelihood blocks using measured cost reserves; one unpredictable task may overrun'
    write_json(root/'forward_records.json',forward_records)
    write_json(root/'solver_events.json',ev); write_json(root/'summary.json',summary)
    return summary
