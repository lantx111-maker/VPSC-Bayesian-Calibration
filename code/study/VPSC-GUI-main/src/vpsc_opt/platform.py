"""Operating-system boundaries and explicitly labelled solver cost accounting."""
import math
from pathlib import Path
import platform
import re


def is_windows():
    return platform.system() == 'Windows'


def executable_name():
    return 'vpsc8.exe' if is_windows() else 'vpsc8'


def resolve_executable(filename, base):
    path = Path(filename).expanduser()
    path = (Path(base)/path).resolve() if not path.is_absolute() else path
    # Portable example configurations omit the Windows extension.
    if is_windows() and not path.suffix and not path.exists():
        candidate = path.with_name(path.name+'.exe')
        if candidate.is_file():
            return candidate
    return path


def solver_cost(stderr, elapsed, timed, started=True):
    """Keep CPU measurements separate from a positive, honest budget proxy.

    /usr/bin/time -p rounds very short calls to zero. Neither rounded zero nor
    an unavailable timer should let native evaluations consume a free budget.
    The wall fallback is for this single-threaded external process only.
    """
    cpu = None
    if timed:
        values = [re.search(rf'(?m)^{kind}\s+([0-9.]+)\s*$', stderr) for kind in ('user','sys')]
        if all(values):
            try:
                parsed = [float(match.group(1)) for match in values]
                if all(math.isfinite(value) and value >= 0 for value in parsed):
                    cpu = sum(parsed)
            except ValueError:
                pass
    if cpu is not None and cpu > 0:
        return {'cpu_seconds':cpu, 'cost_seconds':cpu, 'cpu_time_measured':True,
                'cost_basis':'process_cpu_seconds', 'cost_measure':'user+sys seconds from /usr/bin/time -p'}
    if not started:
        return {'cpu_seconds':None, 'cost_seconds':0., 'cpu_time_measured':False,
                'cost_basis':'not_started', 'cost_measure':'external process was not started'}
    reason = 'timer unavailable' if not timed else ('timer rounded to zero' if cpu == 0 else 'timer output missing or invalid')
    return {'cpu_seconds':None, 'cost_seconds':max(float(elapsed),1e-9), 'cpu_time_measured':False,
            'cost_basis':'wall_seconds_proxy',
            'cost_measure':f'wall seconds for external process; CPU unavailable ({reason}); single-thread budget proxy'}


def timing_summary(events):
    """Metadata for aggregate reports without changing numerical algorithms.

    Legacy *_core_seconds and charged_cpu_seconds names remain budget-accounting
    APIs. When a wall proxy is used, they must not be cited as measured core time.
    """
    live = [event for event in events if not event.get('cached')]
    fallback = [event for event in live if 'wall_seconds_proxy' in event.get('cost_basis','')]
    cached_fallback = [event for event in events if event.get('cached') and 'wall_seconds_proxy' in event.get('cost_basis','')]
    bases = sorted({event.get('cost_basis','runner_reported_seconds') for event in events})
    measured = sum(event.get('measured_cpu_seconds',event.get('cpu_seconds',0.)) or 0. for event in live)
    complete_cpu = not fallback and all(event.get('cpu_time_measured',True) for event in live)
    return {'cost_basis':('cpu_plus_wall_seconds_proxy' if fallback or cached_fallback else
                          'process_cpu_seconds' if bases and bases == ['process_cpu_seconds'] else 'runner_reported_seconds'),
            'solver_cost_bases':bases,
            'solver_cpu_time_measured':complete_cpu,
            'solver_cpu_seconds':measured if complete_cpu else None,
            'measured_solver_cpu_seconds':measured,
            'solver_budget_seconds':sum(event.get('charged_cpu_seconds',event.get('cpu_seconds',0.)) for event in events),
            'solver_fallback_evaluations':len(fallback), 'cached_fallback_requests':len(cached_fallback),
            'core_seconds_interpretation':('Python CPU plus solver budget costs; includes wall-time proxies, not measured core time'
                                           if fallback or cached_fallback else 'Python CPU plus runner-reported solver costs')}
