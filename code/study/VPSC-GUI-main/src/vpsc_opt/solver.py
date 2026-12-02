"""Immutable external builds, content-addressed results and explicit failure receipts."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import numpy as np
from .cases import TEMPLATES, stage_task, parse_response
from .platform import executable_name, is_windows, solver_cost


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


class SolverFailure(RuntimeError):
    pass


def build_solver(source, destination, compiler=None, extra_flags=()):
    compiler = str(compiler or os.environ.get('FC') or 'gfortran')
    resolved_compiler = shutil.which(compiler)
    if resolved_compiler is None:
        raise SolverFailure(f'GNU Fortran compiler not found: {compiler}. Install gfortran and add it to PATH, or set FC / --compiler to its executable path (without flags).')
    compiler = str(Path(resolved_compiler).resolve())
    source = Path(source).resolve(); dest = Path(destination).resolve(); dest.mkdir(parents=True,exist_ok=True)
    files = ['vpsc8dim.for','vpsc8main.for','vpsc8sub.for']
    for name in files:
        shutil.copy2(source/name,dest/name)
    executable = dest/executable_name()
    args = [compiler,'-O2','-fdefault-real-8','-std=legacy',*map(str,extra_flags),*files,'-o',executable.name]
    try:
        result = subprocess.run(args,cwd=dest,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=180)
    except (OSError,subprocess.TimeoutExpired) as exc:
        (dest/'compile.log').write_text(str(exc)+'\n',encoding='utf-8')
        raise SolverFailure(f'Fortran compilation could not complete; inspect {dest/"compile.log"}: {exc}') from exc
    (dest/'compile.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:
        raise SolverFailure(f"Compilation failed; inspect {dest/'compile.log'}")
    version = subprocess.run([compiler,'--version'],capture_output=True,text=True,encoding='utf-8',errors='replace',check=True,timeout=30).stdout
    write_json(dest/'build_manifest.json',{'source':str(source),'source_sha256':{n:digest_file(source/n) for n in files},
               'command':args,'compiler_version':version,'executable_sha256':digest_file(executable),
               'platform':platform.uname()._asdict()})
    return executable


class VPSCRunner:
    def __init__(self, executable, case, cache, timeout=180.):
        self.executable = Path(executable).resolve(); self.case = case
        self.cache = Path(cache).resolve(); self.cache.mkdir(parents=True,exist_ok=True)
        self.timeout = timeout
        self.executable_hash = digest_file(self.executable)
        self.templates = {p.name:digest_file(p) for p in TEMPLATES.glob('*.sx')}
        self.adapter_hash = {name:digest_file(Path(__file__).with_name(name)) for name in ('solver.py','platform.py','cases.py','space.py','parameters.py','constitutive.py')}
        self.memory = {}; self.events = []; self.timings = {}; self.cost_bases = {}

    def cache_key(self, theta, task):
        payload = {'adapter':3, 'adapter_sha256':self.adapter_hash, 'executable':self.executable_hash, 'templates':self.templates,
                   'case':self.case, 'theta':np.asarray(theta,float).tolist(), 'task':task}
        return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def evaluate(self, theta, task, _attempt=0, _failed_attempts=None):
        _failed_attempts=[] if _failed_attempts is None else _failed_attempts
        key = self.cache_key(theta,task)
        if key in self.memory:
            self.events.append({'task':task['name'],'cached':True,'wall_seconds':0.,'cpu_seconds':0.,
                               'historical_wall_seconds':self.timings[key][0],'historical_cpu_seconds':self.timings[key][1],
                               'charged_cpu_seconds':0.,'cost_seconds':0.,'measured_cpu_seconds':0.,**self.cost_bases[key]})
            return self.memory[key]
        index = self.cache/(key+'.json')
        if index.exists():
            meta = json.loads(index.read_text(encoding='utf-8')); run = Path(meta['run_dir'])
            response_file = run/'response.npz'
            if response_file.exists() and digest_file(response_file) == meta['response_sha256']:
                response = dict(np.load(response_file,allow_pickle=False)); response['run_dir'] = str(run)
                self.memory[key] = response
                historical_wall=meta.get('creation_wall_seconds',meta['wall_seconds'])
                historical_cpu=meta.get('creation_cost_seconds',meta.get('creation_cpu_seconds',meta['cpu_seconds']))
                self.timings[key] = (historical_wall,historical_cpu)
                self.cost_bases[key] = {'cost_basis':meta.get('creation_cost_basis',meta.get('cost_basis','runner_reported_seconds')),
                                       'cpu_time_measured':meta.get('creation_cpu_time_measured',meta.get('cpu_time_measured',True))}
                self.events.append({'task':task['name'],'cached':True,'wall_seconds':0.,'cpu_seconds':0.,
                                   'historical_wall_seconds':historical_wall,'historical_cpu_seconds':historical_cpu,
                                   'charged_cpu_seconds':historical_cpu,'cost_seconds':0.,'measured_cpu_seconds':0.,**self.cost_bases[key]})
                return response
        run = Path(tempfile.mkdtemp(prefix=key[:20]+'-',dir=self.cache))
        receipt = {'cache_key':key,'run_dir':str(run),'task':task,'parameters':dict(zip(self.case['parameter_names'],map(float,theta))),
                   'executable_sha256':self.executable_hash,'adapter_sha256':self.adapter_hash,'success':False,'numerical_attempt':_attempt+1}
        start = time.perf_counter()
        process_start = None; process_elapsed = 0.; timed = False
        try:
            staged_case=dict(self.case)
            if _attempt:staged_case['iteration_limits']=self.case['retry_iteration_limits']
            receipt['iteration_limits']=staged_case.get('iteration_limits',[500,500,50])
            receipt['observation_map'] = stage_task(staged_case,theta,task,run)
            receipt['input_sha256'] = {p.name:digest_file(p) for p in run.iterdir() if p.is_file()}
            args = [str(self.executable)]
            timed = not is_windows() and Path('/usr/bin/time').is_file()
            if timed:
                args = ['/usr/bin/time','-p',*args]
            env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LC_ALL='C')
            with (run/'stdout.log').open('w',encoding='utf-8') as out, (run/'stderr.log').open('w',encoding='utf-8') as err:
                process_start = time.perf_counter()
                try:
                    result = subprocess.run(args,cwd=run,stdin=subprocess.DEVNULL,stdout=out,stderr=err,timeout=self.timeout,env=env)
                finally:
                    process_elapsed = time.perf_counter()-process_start
            receipt['returncode'] = result.returncode
            if result.returncode:
                raise ValueError(f"External process returned {result.returncode}")
            native_log = (run/'stdout.log').read_text(encoding='utf-8',errors='replace')
            if (run/'RUN_LOG.OUT').exists():
                native_log += (run/'RUN_LOG.OUT').read_text(encoding='utf-8',errors='replace')
            if 'CONVERGENCE FAILED' in native_log.upper() or 'NO ELASTIC SELF-CONSISTENT CONVERGENCE' in native_log.upper():
                raise ValueError('Native convergence failed; finite completed output is not accepted')
            if not re.search(r'(?m)^\s*TIME ELAPSED\s+[0-9.]+\s*secs',native_log):
                raise ValueError('Missing normal termination marker; native STOP is not accepted')
            response = parse_response(self.case,run,task)
            receipt.update(solver_cost((run/'stderr.log').read_text(encoding='utf-8',errors='replace'),process_elapsed,timed))
            receipt.update(success=True,wall_seconds=time.perf_counter()-start)
            creation_cost = receipt['cost_seconds']+sum(a['cost_seconds'] for a in _failed_attempts)
            creation_measured = receipt['cpu_time_measured'] and all(a['cpu_time_measured'] for a in _failed_attempts)
            creation_bases = {receipt['cost_basis'],*(a['cost_basis'] for a in _failed_attempts)}
            creation_basis = next(iter(creation_bases)) if len(creation_bases)==1 else 'cpu_and_wall_seconds_proxy'
            receipt.update(creation_cpu_seconds=creation_cost if creation_measured else None,creation_cost_seconds=creation_cost,
                           creation_cost_basis=creation_basis,creation_cpu_time_measured=creation_measured,
                           creation_wall_seconds=receipt['wall_seconds']+sum(a['wall_seconds'] for a in _failed_attempts),
                           previous_attempt_receipts=[a['receipt'] for a in _failed_attempts])
            receipt['output_sha256']={name:digest_file(run/name) for name in ('STR_STR.OUT','ACT_PH1.OUT','TEX_PH1.OUT','RUN_LOG.OUT')}
            if self.case['material']=='bcc':
                receipt['output_sha256']['DIS_DEN.OUT']=digest_file(run/'DIS_DEN.OUT')
            np.savez_compressed(run/'response.npz',**response)
            receipt['response_sha256'] = digest_file(run/'response.npz')
            write_json(run/'receipt.json',receipt)
            write_json(index,receipt)
            response['run_dir'] = str(run); self.memory[key] = response
            self.timings[key] = (receipt['creation_wall_seconds'],creation_cost)
            self.cost_bases[key] = {'cost_basis':creation_basis,'cpu_time_measured':creation_measured}
            self.events.append(self._event(task,receipt))
            return response
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            stderr = (run/'stderr.log').read_text(encoding='utf-8',errors='replace') if (run/'stderr.log').exists() else ''
            receipt.update(solver_cost(stderr,process_elapsed,timed,started=process_start is not None))
            receipt.update(error=f'{type(exc).__name__}: {exc}',wall_seconds=time.perf_counter()-start)
            write_json(run/'receipt.json',receipt)
            self.events.append(dict(self._event(task,receipt),failed=True))
            if _attempt==0 and self.case.get('retry_iteration_limits') and 'convergence' in str(exc).lower():
                prior=_failed_attempts+[{'receipt':str(run/'receipt.json'),'cost_seconds':receipt['cost_seconds'],'wall_seconds':receipt['wall_seconds'],
                                        'cost_basis':receipt['cost_basis'],'cpu_time_measured':receipt['cpu_time_measured']}]
                return self.evaluate(theta,task,_attempt=1,_failed_attempts=prior)
            raise SolverFailure(f"VPSC evaluation failed: {exc}; receipt: {run/'receipt.json'}") from exc

    @staticmethod
    def _event(task, receipt):
        # Legacy cpu_seconds stays numeric for existing analytic/custom runners;
        # null measured_cpu_seconds is the authoritative unavailable-CPU marker.
        return {'task':task['name'],'cached':False,'wall_seconds':receipt['wall_seconds'],
                'cpu_seconds':receipt['cpu_seconds'] or 0.,'measured_cpu_seconds':receipt['cpu_seconds'],
                'cost_seconds':receipt['cost_seconds'],'charged_cpu_seconds':receipt['cost_seconds'],
                'historical_cpu_seconds':receipt['cost_seconds'],
                'cpu_time_measured':receipt['cpu_time_measured'],'cost_basis':receipt['cost_basis'],'cost_measure':receipt['cost_measure']}
