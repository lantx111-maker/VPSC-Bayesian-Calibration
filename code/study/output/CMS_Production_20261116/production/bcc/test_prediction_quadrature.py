"""Repeated retained states require one physical call, retaining multiplicity."""
from collections import Counter
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import postprocess_bcc as post


def test_repeated_states_do_not_race_and_keep_quadrature_weights(tmp_path,monkeypatch):
    class Target:
        def __init__(self):
            self.space=SimpleNamespace(d=6,valid=lambda z:np.all((z>=0)&(z<=1)),physical=lambda z:np.asarray(z))
            self.case={'tasks':[{'name':'plane_strain','role':'prediction'}],'stress_samples':2,'tau_ref_MPa':20.}
            self.runner=SimpleNamespace(events=[]);self.counts=Counter();self.active=set();self.lock=threading.Lock()
        def evaluate(self,z,task):
            key=tuple(z)
            with self.lock:
                if key in self.active:raise RuntimeError('Concurrent request for the same compressible response')
                self.active.add(key);self.counts[key]+=1
            try:
                time.sleep(.003)
                return {'vector':np.array([np.sum(z),np.sum(z*z)])}
            finally:
                with self.lock:self.active.remove(key)
        def cost_snapshot(self,start=0):return {'native_histories':sum(self.counts.values())}
    target=Target();ref={'z':np.array([[.1]*6,[.8]*6]),'weights':np.array([.5,.5]),'summary':{'ess':500.}}
    sample=tmp_path/'mh_11';sample.mkdir();(sample/'sampling_summary.json').write_text(json.dumps({'diagnostics':{'converged':True}}))
    np.savez_compressed(sample/'chains.npz',unit_chains=np.full((4,16,6),.4),burn=np.array(0))
    monkeypatch.setattr(post,'HERE',tmp_path);monkeypatch.setattr(post,'target_for',lambda seed:target);monkeypatch.setattr(post,'load_reference',lambda seed:ref)
    # Receipt accounting is independently audited against real native receipts;
    # this regression exercises repeated-state physical evaluation and weights.
    monkeypatch.setattr(post,'prediction_creation_ledger',lambda target,out:None)
    post.predictions(11,workers=4)
    assert sum(target.counts.values())==3
    result=np.load(tmp_path/'prediction_11'/'mh_native_prediction.npz')
    assert result['prediction'].shape==(64,2)
    assert np.allclose(result['prediction'],[2.4,.96])
