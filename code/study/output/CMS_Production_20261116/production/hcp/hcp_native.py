"""Deterministic HCP native numerical hierarchy, with complete cost receipts.

Each evaluation tries the original fixed-point solver, then stress mixing .50,
then .75, always at the same 60 increments and 1e-4 residual tests. A cached
failed attempt is reusable evidence of numerical failure, never a target zero.
All three variants solve the same converged fixed-point equations.
"""
from pathlib import Path
import hashlib
import json
import sys
import threading

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'VPSC-GUI-main/src'))
from vpsc_opt.solver import VPSCRunner,SolverFailure,digest_file,write_json
from hcp_native_slots import native_slot


class HCPHierarchyRunner:
    def __init__(self,executable,case,cache=None,timeout=180.):
        self.case=case;self.timeout=timeout;self.cache=Path(cache or HERE/'cache')
        self.executables=[Path(executable).resolve(),
            ROOT/'output/CMS_Production_20261116/native_stressmix_0p50_build/vpsc8',
            ROOT/'output/CMS_Production_20261116/native_stressmix_0p75_build/vpsc8']
        self.caches=[self.cache,self.cache.with_name(self.cache.name+'_stressmix0p50'),self.cache.with_name(self.cache.name+'_stressmix0p75')]
        self.hashes=[digest_file(p) for p in self.executables]
        self.executable=self.executables[0];self.events=[];self.selections=[];self.lock=threading.Lock()
        r=VPSCRunner(self.executable,case,self.cache,timeout)
        self._primary_keyer=r
        self.templates=r.templates;self.adapter_hash=r.adapter_hash
        self.known_rejections={}
        # A persistent immutable-receipt index avoids rescanning a very
        # large content-addressed success cache for every process startup.
        self.failure_index=self.cache/'.hcp_numerical_failure_index.json'
        if self.failure_index.exists():
            saved=json.loads(self.failure_index.read_text())
            for label,paths in saved.items():
                variant,key=label.split(':',1);known=[]
                for path in paths:
                    metadata=json.loads(Path(path).read_text())
                    if metadata.get('cache_key')!=key or metadata.get('success'):
                        raise RuntimeError('Cached numerical-failure index contradicts its immutable receipt')
                    known.append((Path(path),metadata))
                self.known_rejections[(int(variant),key)]=known
        else:
            # Index only rejected keys once. Successful physical histories have a
            # top-level index; listing every cache directory for every new proposal
            # would otherwise make long populations needlessly quadratic in size.
            for variant,cache in enumerate(self.caches):
                if not cache.exists():continue
                successful_prefixes={p.name[:20] for p in cache.glob('*.json')}
                failed_keys=set()
                for run in cache.iterdir():
                    if run.name[:20] in successful_prefixes or not run.is_dir():continue
                    receipt=run/'receipt.json'
                    if receipt.exists():
                        metadata=json.loads(receipt.read_text())
                        if not metadata['success']:failed_keys.add(metadata['cache_key'])
                for key in failed_keys:
                    known=self._known_failure(type('CacheLocation',(),{'cache':cache})(),key)
                    if known:self.known_rejections[(variant,key)]=known
        self._persist_failure_index()
        self.protocol={'order':['original','stressmix0.50','stressmix0.75'],
            'executable_paths':list(map(str,self.executables)),'ordered_executable_sha256':self.hashes,
            'increments':2*case['strain_steps'],'tolerances':case['tolerances'],
            'native_retry_iteration_limits':case['retry_iteration_limits'],
            'failure_policy':'Raise if every hierarchy variant fails; failed finite histories are never accepted or assigned zero likelihood',
            'same_fixed_point':'Stress mixing vanishes when SAV=SBAR at convergence',
            'implementation_sha256':digest_file(__file__)}
        self.executable_hash=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
    def _persist_failure_index(self):
        import fcntl,os,tempfile
        with self.failure_index.with_suffix('.lock').open('a+') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            records=json.loads(self.failure_index.read_text()) if self.failure_index.exists() else {}
            for (variant,key),known in self.known_rejections.items():records[f'{variant}:{key}']=[str(p) for p,_ in known]
            with tempfile.NamedTemporaryFile('w',dir=self.cache,prefix='.hcp_failure_index_',delete=False) as out:
                json.dump(records,out);name=out.name
            os.replace(name,self.failure_index)
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN)

    def cache_key(self,theta,task):
        """Primary physical cache key; selected fallback is separately traced."""
        return self._primary_keyer.cache_key(theta,task)
    @staticmethod
    def _known_failure(leaf,key):
        receipts=[]
        for p in leaf.cache.glob(key[:20]+'*/receipt.json'):
            m=json.loads(p.read_text())
            if m.get('cache_key')==key and not m['success']:receipts.append((p,m))
        # Native convergence failure is only final after the prescribed retry.
        final=[(p,m) for p,m in receipts if m.get('numerical_attempt')==2]
        if not final:return None
        p,m=max(final,key=lambda pair:pair[0].stat().st_mtime_ns)
        # A retry failure receipt does not itself retain its preceding attempt
        # pointer. Choose the most recent first attempt preceding that retry.
        first=[(q,a) for q,a in receipts if a.get('numerical_attempt')==1 and q.stat().st_mtime_ns<=p.stat().st_mtime_ns]
        previous=[max(first,key=lambda pair:pair[0].stat().st_mtime_ns)] if first else []
        return previous+[(p,m)]
    def evaluate(self,theta,task):
        rejected=[];all_events=[]
        for variant,(exe,cache) in enumerate(zip(self.executables,self.caches)):
            # A fresh runner isolates thread-local event histories; native disk
            # caches still reuse immutable content-addressed physical histories.
            leaf=VPSCRunner(exe,self.case,cache,self.timeout);key=leaf.cache_key(theta,task)
            known=None if (cache/(key+'.json')).exists() else self.known_rejections.get((variant,key))
            if known:
                for path,receipt in known:
                    e={'task':task['name'],'cached':True,'failed':True,'wall_seconds':0.,'cpu_seconds':0.,
                       'cost_seconds':0.,'measured_cpu_seconds':0.,'charged_cpu_seconds':receipt['cost_seconds'],
                       'historical_cpu_seconds':receipt['cost_seconds'],'historical_wall_seconds':receipt['wall_seconds'],
                       'cost_basis':receipt['cost_basis'],'cpu_time_measured':receipt['cpu_time_measured'],
                       'native_variant':variant,'native_executable_sha256':self.hashes[variant],
                       'cached_failed_receipt':str(path)}
                    all_events.append(e)
                rejected.append({'variant':variant,'cached_failure_receipts':[str(p) for p,_ in known]})
                continue
            try:
                with native_slot():result=leaf.evaluate(theta,task)
            except SolverFailure as exc:
                for event in leaf.events:event.update(native_variant=variant,native_executable_sha256=self.hashes[variant])
                all_events.extend(leaf.events);rejected.append({'variant':variant,'error':str(exc)})
                known=self._known_failure(leaf,key)
                if known:
                    with self.lock:
                        self.known_rejections[(variant,key)]=known
                        self._persist_failure_index()
                continue
            for event in leaf.events:event.update(native_variant=variant,native_executable_sha256=self.hashes[variant])
            all_events.extend(leaf.events)
            selection={'task':task['name'],'primary_cache_key':key if variant==0 else
                       self.cache_key(theta,task),
                       'selected_variant':variant,'selected_executable_sha256':self.hashes[variant],
                       'run_dir':result['run_dir'],'rejected':rejected}
            with self.lock:self.events.extend(all_events);self.selections.append(selection)
            return result
        with self.lock:self.events.extend(all_events)
        raise SolverFailure('Every predeclared HCP native numerical hierarchy variant failed: '+json.dumps(rejected))
    def save_protocol(self,path):write_json(path,dict(self.protocol,hierarchy_sha256=self.executable_hash))

