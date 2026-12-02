"""Original-target MH/DA with fixed singular feature-eigendirection steps.

For eta=T(z), the conditional line target is pi_z(T^-1(eta))/|J_T(z)|.
The symmetric scalar Gaussian therefore uses the FULL feature-Jacobian
ratio. Each fixed direction kernel is reversible on its conditional lines;
their state-independent mixture with independence MH/DA is reversible too.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import numpy as np


def direction_log_ratio(transform, current, candidate):
    return float(transform.log_jacobian(current)[0] - transform.log_jacobian(candidate)[0])


def da_log_acceptance(exact_current, exact_new, screen_current, screen_new, log_reverse_minus_forward):
    return (min(0., screen_new-screen_current+log_reverse_minus_forward)
            + min(0., exact_new-exact_current+screen_current-screen_new))


def direction_mixture_sample(exact, screen, proposal, initial, steps=1000, seed=1, mode='da', state=None,
                             eigenvalues=None, eigenvectors=None, independence_probability=.5):
    if mode not in ('mh', 'da'):
        raise ValueError(mode)
    values, vectors = np.asarray(eigenvalues, float), np.asarray(eigenvectors, float)
    d = len(initial)
    if values.shape != (d,) or vectors.shape != (d, d) or np.any(values <= 0):
        raise ValueError('Positive frozen eigendirection variances required')
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(d), rtol=0, atol=1e-10)
    if not 0 <= independence_probability <= 1:
        raise ValueError('Kernel probability outside [0,1]')
    rng = np.random.default_rng(seed)
    current = np.asarray(initial, float).copy()
    if state is None:
        logp = float(exact(current))
        logscreen = float(screen(current)) if mode == 'da' else 0.
    else:
        logp, logscreen = state['logp'], state['logscreen']
    logq = float(proposal.logpdf(current)[0])
    samples, logs = [], []
    accepted = stage1 = 0
    calls = int(state is None)
    proposals = proposal.sample(steps, rng)
    logqs = proposal.logpdf(proposals)
    if independence_probability == 1:
        component = np.zeros(steps, dtype=np.int8)
    elif independence_probability == 0:
        component = np.ones(steps, dtype=np.int8)
    else:
        component = (rng.random(steps) >= independence_probability).astype(np.int8)
    directions = rng.integers(0, d, steps)
    scalar_steps = np.full(steps, np.nan)
    lp_proposed = np.full(steps, np.nan)
    screen_proposed = np.full(steps, np.nan)
    passed, taken = np.zeros(steps, bool), np.zeros(steps, bool)
    ratios = np.zeros(steps)
    feature_proposals = np.full((steps, d), np.nan)
    for i in range(steps):
        if component[i] == 1:
            direction = directions[i]
            delta = np.sqrt(values[direction]) * rng.normal()
            scalar_steps[i] = delta
            feature = proposal.transform(current)[0] + vectors[:, direction] * delta
            candidate = proposal.inverse(feature)[0]
            proposals[i], feature_proposals[i] = candidate, feature
            valid = np.all((candidate >= 0) & (candidate <= 1))
            logqs[i] = proposal.logpdf(candidate)[0]
            ratio = direction_log_ratio(proposal, current, candidate) if valid else 0.
        else:
            candidate = proposals[i]
            valid = np.all((candidate >= 0) & (candidate <= 1))
            ratio = logq - logqs[i]
        ratios[i] = ratio
        # Outside-domain draws retain their actual sentinel/proposal and have
        # zero target mass. Neither clipping nor an unaccounted truncation is used.
        screen_new = (float(screen(candidate)) if mode == 'da' else 0.) if valid else -np.inf
        screen_proposed[i] = screen_new
        loga = min(0., screen_new-logscreen+ratio) if mode == 'da' else 0.
        if np.isfinite(screen_new) and np.log(rng.random()) < loga:
            stage1 += 1
            newlogp = float(exact(candidate))
            calls += 1
            lp_proposed[i], passed[i] = newlogp, True
            loga2 = (min(0., newlogp-logp+logscreen-screen_new) if mode == 'da'
                     else min(0., newlogp-logp+ratio))
            if np.isfinite(newlogp) and np.log(rng.random()) < loga2:
                current, logp, logscreen, logq = candidate.copy(), newlogp, screen_new, float(logqs[i])
                accepted += 1
                taken[i] = True
        samples.append(current.copy())
        logs.append(logp)
    branch_stats = {}
    for label, name in ((0, 'independence'), (1, 'single_feature_eigendirection')):
        selected = component == label
        branch_stats[name] = {'attempts': int(selected.sum()), 'stage1_passed': int(passed[selected].sum()),
                              'accepted': int(taken[selected].sum())}
    return {'samples': np.asarray(samples), 'log_density': np.asarray(logs), 'accepted': accepted,
        'stage1_accepted': stage1, 'exact_calls': calls, 'iterations': steps, 'branch_stats': branch_stats,
        'state': {'logp': logp, 'logscreen': logscreen},
        'proposal_trace': {'proposed_z': proposals, 'proposed_logq': logqs, 'proposed_screen': screen_proposed,
            'proposed_logp': lp_proposed, 'stage1_passed': passed, 'accepted': taken, 'component': component,
            'direction_index': np.where(component == 1, directions, -1), 'scalar_feature_step': scalar_steps,
            'proposed_feature_coordinates': feature_proposals, 'component_log_q_reverse_minus_forward': ratios}}


def corrected_direction_chains(target, problem, proposal, outdir, seed=2026111602, mode='da', batch_steps=600,
                               burn=300, max_extensions=256, screen_kind='marginal', workers=4,
                               eigenvalues=None, eigenvectors=None, independence_probability=.5, frozen_contract=None):
    from production_common import save_json, json_safe, marginal_screen, diagnostic_summaries
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    started, cpu, event0 = time.perf_counter(), time.process_time(), len(target.runner.events)
    target.phase = 'corrected_sampling_' + mode + '_fixed_single_feature_eigendirection'
    frozen = proposal.serialise()
    frozen['transition_kernel'] = {'independence_probability': independence_probability,
        'feature_RW_eigenvalues': eigenvalues, 'feature_RW_eigenvectors_columns': eigenvectors,
        'direction_selection': 'uniform over12 frozen eigenvectors; scalarN(0,eigenvalue); no sqrt(d) multiplier',
        'RW_ratio': 'FULL log|J_T(current)|-log|J_T(candidate)|', 'screen_tempering': 1.,
        'sampling_layout': {'seed': seed, 'mode': mode, 'screen_kind': screen_kind,
                            'batch_steps': batch_steps, 'burn_per_chain': burn},
        'frozen_input_contract': frozen_contract or {}}
    identity = hashlib.sha256(json.dumps(json_safe(frozen), sort_keys=True, allow_nan=False).encode()).hexdigest()
    screen = (lambda z: marginal_screen(problem, z)) if screen_kind == 'marginal' else problem.loglike
    if (outdir / 'chains.npz').exists():
        previous = json.loads((outdir / 'sampling_summary.json').read_text())
        old = np.load(outdir / 'chains.npz')
        if previous['frozen_kernel_sha256'] != identity:
            raise RuntimeError('Frozen kernel identity changed on resume')
        if previous['mode'] != mode or previous['seed'] != seed or previous['screen'] != (screen_kind if mode == 'da' else None):
            raise RuntimeError('Retained kernel identity changed on resume')
        if previous['burn_per_chain'] != burn or previous['steps_per_chain'] % batch_steps:
            raise RuntimeError('Retained batch/burn layout changed on resume')
        if previous['diagnostics']['converged']:
            return old['unit_chains'][:, burn:], previous
        starts = previous['initial_states']
        oldz, oldlp = old['unit_chains'], old['log_density']
        chains, logs = [[oldz[j]] for j in range(4)], [[oldlp[j]] for j in range(4)]
        states = [{'logp': oldlp[j, -1], 'logscreen': float(screen(oldz[j, -1])) if mode == 'da' else 0.} for j in range(4)]
        stats, first_extension = previous['stats'], oldz.shape[1] // batch_steps
        prior_phases = previous['execution_phases']
    else:
        save_json(outdir / 'frozen_sampling_proposal.json', frozen)
        rng, starts = np.random.default_rng(seed), []
        while len(starts) < 4:
            starts.extend([z for z in proposal.sample(16, rng) if target.space.valid(z)][:4-len(starts)])
        chains, logs, states, stats, first_extension, prior_phases = ([[] for _ in range(4)], [[] for _ in range(4)], [None]*4, [], 0, [])
    phase_index = len(prior_phases) + 1
    for extension in range(first_extension, max_extensions):
        def one(j):
            initial = starts[j] if not chains[j] else chains[j][-1][-1]
            return direction_mixture_sample(target.exact, screen, proposal, initial, steps=batch_steps,
                seed=seed+j*100000+extension*7919, mode=mode, state=states[j], eigenvalues=eigenvalues,
                eigenvectors=eigenvectors, independence_probability=independence_probability)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = list(pool.map(one, range(4)))
        for j, r in enumerate(result):
            chains[j].append(r['samples'])
            logs[j].append(r['log_density'])
            states[j] = r['state']
            np.savez_compressed(outdir / f'proposal_trace_chain_{j+1}_extension_{extension+1:02d}.npz', **r['proposal_trace'])
            stats.append({'chain': j+1, 'extension': extension+1,
                **{k: v for k, v in r.items() if k not in ('samples', 'log_density', 'state', 'proposal_trace')}})
        z, lp = np.array([np.concatenate(c) for c in chains]), np.array([np.concatenate(c) for c in logs])
        post = z[:, burn:]
        diagnostics = diagnostic_summaries(problem, post)
        np.savez_compressed(outdir / 'chains.npz', unit_chains=z, log_density=lp, burn=np.array(burn),
            physical_samples=target.space.physical(post.reshape(-1, target.space.d)))
        phase = {'index': phase_index, 'workers': workers, 'start_steps_per_chain': first_extension*batch_steps,
            'end_steps_per_chain': z.shape[1], 'cost': target.cost_snapshot(event0),
            'wall_seconds': time.perf_counter()-started, 'python_cpu_seconds': time.process_time()-cpu}
        phases = prior_phases + [phase]
        combined = {}
        for key in {k for p in phases for k in p['cost']}:
            values = [p['cost'].get(key, 0) for p in phases]
            combined[key] = all(values) if all(isinstance(v, bool) for v in values) else sum(values)
        report = {'mode': mode, 'screen': screen_kind if mode == 'da' else None,
            'screen_formula': 'unchanged GP predictive Gaussian with Sigma_obs+K_GP' if mode == 'da' else None,
            'proposal': 'fixed50/50 independence and uniform single frozen feature-eigendirection Gaussian; full feature-Jacobian stage1 ratio; original-minus-screen stage2',
            'frozen_kernel_sha256': identity, 'RW_coordinate_space': 'conditional finite-shear Voce features',
            'independence_probability': independence_probability, 'seed': seed, 'burn_per_chain': burn,
            'steps_per_chain': z.shape[1], 'diagnostics': diagnostics, 'stats': stats,
            'exact_calls': sum(s['exact_calls'] for s in stats),
            'acceptance': sum(s['accepted'] for s in stats)/(4*z.shape[1]),
            'stage1_acceptance': sum(s['stage1_accepted'] for s in stats)/(4*z.shape[1]),
            'cost': combined, 'wall_seconds': sum(p['wall_seconds'] for p in phases),
            'python_cpu_seconds': sum(p['python_cpu_seconds'] for p in phases), 'execution_phases': phases,
            'initial_states': starts, 'proposal_unchanged_after_burn': True,
            'status': 'qualified' if diagnostics['converged'] else 'extending',
            'source': 'prespecified single reliability repair; old trajectories excluded from retained samples'}
        save_json(outdir / 'sampling_summary.json', report)
        target.save_events(outdir / f'native_events_phase_{phase_index:02d}.json.gz', event0)
        print(f'HCP12 {mode} singleDirection n={z.shape[1]} Rhat={diagnostics["rhat_max"]:.4f} ESS={diagnostics["ess_min"]:.1f}', flush=True)
        if diagnostics['converged']:
            return post, report
        if (outdir / 'STOP_AT_BATCH_BOUNDARY').exists():
            return post, report
    raise RuntimeError('Single-direction corrected chains remain unqualified: ' + str(outdir))
