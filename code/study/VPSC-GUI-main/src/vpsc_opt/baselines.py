"""Point-estimation controls; these results are not posterior samples."""
from pathlib import Path
import json
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import differential_evolution, least_squares
from scipy.stats import norm
from .cases import parameter_space
from .gp import BlockGP
from .solver import VPSCRunner, write_json


class _BudgetReached(Exception):
    pass


def optimise(space, residual, method, budget=100, seed=0,initial=None):
    if method not in ('least_squares','differential_evolution','gp_ei') or budget < 4:
        raise ValueError('Choose a supported method and budget >=4')
    rng = np.random.default_rng(seed); history = []; best = None; residual_size = None
    def evaluate(z, vector=False):
        nonlocal best, residual_size
        if len(history) >= budget:
            raise _BudgetReached
        if not space.valid(z):
            if vector and residual_size is None:
                raise ValueError('A counted feasible evaluation must precede vector penalties')
            return 1e50 if not vector else np.full(residual_size,1e20)
        r = np.asarray(residual(z)); residual_size = len(r); value = float(r@r)
        history.append({'unit':np.asarray(z).tolist(),'objective':value})
        if best is None or value < best['objective']:
            best = history[-1]
        return r if vector else value
    try:
        if initial is not None:evaluate(np.asarray(initial,float))
        if method=='differential_evolution':
            differential_evolution(evaluate,[(0.,1.)]*space.d,seed=seed,popsize=5,
                                  maxiter=max(1,budget//(5*space.d)),polish=False,tol=0.,x0=initial)
        else:
            n0 = min(max(8,4*space.d),budget//2)
            for z in space.design(n0,seed):
                evaluate(z)
            if method=='least_squares':
                starts = sorted(history,key=lambda x:x['objective'])[:3]
                for start in starts:
                    least_squares(lambda z:evaluate(z,True),start['unit'],bounds=(np.zeros(space.d),np.ones(space.d)),
                                  diff_step=1e-3,max_nfev=max(1,budget-len(history)),xtol=1e-7,ftol=1e-7,gtol=1e-7)
            else:
                while len(history)<budget:
                    x = np.array([h['unit'] for h in history]); y = np.array([[h['objective']] for h in history])
                    gp = BlockGP().fit(x,y,optimise=True)
                    local = np.clip(np.asarray(best['unit'])+rng.normal(size=(128,space.d))*.1,0,1)
                    candidates = np.vstack([space.design(512,seed+len(history)),[z for z in local if space.valid(z)]])
                    mean = gp.predict(candidates)[:,0]
                    variance = np.maximum(np.diag(gp.scalar_covariance(candidates,candidates))*gp.B[0,0],1e-16)
                    sd = np.sqrt(variance); gain = best['objective']-mean
                    ei = gain*norm.cdf(gain/sd)+sd*norm.pdf(gain/sd)
                    evaluate(candidates[np.argmax(ei)])
    except _BudgetReached:
        pass
    if best is None:
        raise ValueError('No valid baseline evaluations')
    return {'method':method,'best_unit':best['unit'],'best_physical':space.physical(best['unit']).tolist(),
            'best_objective':best['objective'],'objective_calls':len(history),'budget':budget,'seed':seed,'history':history}


def run_baseline(campaign_directory, method, budget=100, seed=0):
    root = Path(campaign_directory).resolve()
    config = json.loads((root/'config.json').read_text(encoding='utf-8')); case = config['case']
    if len(case['texture_weights'])!=1:
        raise ValueError('Residual-based point controls require one fixed texture; use mixture NLL for uncertain texture')
    obs = np.load(root/'observations.npz'); values = obs['values']; L = np.linalg.cholesky(obs['covariance'])
    runner = VPSCRunner(config['executable'],case,root/f'baseline_{method}_{budget}_{seed}_runs')
    tasks = [t for t in case['tasks'] if t['role']=='calibration']
    space = parameter_space(case)
    start = time.perf_counter(); cpu = time.process_time()
    def residual(z):
        prediction = np.concatenate([runner.evaluate(space.physical(z),t)['vector'] for t in tasks])
        return solve_triangular(L,values-prediction,lower=True)
    result = optimise(space,residual,method,budget,seed)
    result.update(wall_seconds=time.perf_counter()-start,
                  core_seconds=time.process_time()-cpu+sum(e.get('cost_seconds',e['cpu_seconds']) for e in runner.events),
                  original_solver_evaluations=sum(not e['cached'] for e in runner.events),
                  interpretation='point estimate; objective-call cap is not a matched-core-time comparison')
    from .platform import timing_summary
    result['cost'] = timing_summary(runner.events)
    write_json(root/f'baseline_{method}_{budget}_{seed}.json',result)
    return result
