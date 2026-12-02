"""Reference-only mixture refit if the first frozen population stays unqualified."""
from pathlib import Path
import json
import shutil
import sys
import time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from scipy.special import logsumexp
from hcp_inference import load_target
from production_hcp import proposal_from,save_events
from production_common import weighted_summary,importance_weights,importance_reference,save_json
from hcp_feature_proposal import VoceFeatureMixture


def weighted_gaussian_components(x,w,clusters=4,seed=196):
    rng=np.random.default_rng(seed);x=np.asarray(x);w=np.asarray(w)/np.sum(w);d=x.shape[1]
    summary=weighted_summary(x,w);anchor=summary['covariance']+np.eye(d)*1e-7
    means=[x[rng.choice(len(x),p=w)]];precision=np.linalg.inv(anchor)
    while len(means)<clusters:
        distance=np.min(np.array([np.einsum('ni,ij,nj->n',x-m,precision,x-m) for m in means]),axis=0)
        p=w*distance;p/=p.sum();means.append(x[rng.choice(len(x),p=p)])
    means=np.array(means);cov=np.array([anchor.copy() for _ in means]);prob=np.full(clusters,1/clusters)
    for _ in range(50):
        terms=[]
        for p,m,c in zip(prob,means,cov):
            r=x-m;sign,det=np.linalg.slogdet(c)
            terms.append(np.log(p)-.5*(d*np.log(2*np.pi)+det+np.einsum('ni,ij,nj->n',r,np.linalg.inv(c),r)))
        terms=np.array(terms).T;responsibility=np.exp(terms-logsumexp(terms,axis=1)[:,None]);weighted=w[:,None]*responsibility
        mass=weighted.sum(axis=0);newmeans=(weighted.T@x)/mass[:,None]
        newcov=[]
        for k,m in enumerate(newmeans):
            r=x-m;newcov.append(r.T@(weighted[:,k,None]*r)/mass[k]+.025*anchor+np.eye(d)*1e-8)
        change=np.max(abs(newmeans-means));means=newmeans;cov=np.array(newcov);prob=mass/mass.sum()
        if change<1e-6:break
    return prob,means,cov


if __name__=='__main__':
    where=HERE/'full/20261116';frozen=where/'reference/frozen'
    while True:
        p=frozen/'reference_summary.json'
        if p.exists():
            try:s=json.loads(p.read_text())
            except json.JSONDecodeError:s={}
            if s.get('status')=='complete':sys.exit(0)
            if s.get('n',0)>=20480 and (frozen/'reference_population.npz').exists():break
        time.sleep(1)
    old=frozen;legacy=where/'reference/frozen_v1_unqualified'
    if legacy.exists():raise RuntimeError('Reference refit was already prepared; inspect before overwriting')
    shutil.move(str(old),legacy);a=np.load(legacy/'reference_population.npz');base=proposal_from(legacy/'frozen_reference_proposal.json')
    valid=np.isfinite(a['logp']);w,ess,lz=importance_weights(a['logp'][valid],a['logq'][valid]);features=base.transform(a['z'][valid])
    probability,means,covariances=weighted_gaussian_components(features,w)
    proposal=VoceFeatureMixture(base.lower.ravel(),base.upper.ravel(),base.theta1,
        np.r_[.8*probability,.2*base.weights],np.vstack([means,base.means]),
        np.concatenate([covariances*1.15,base.covariances]),gamma=base.gamma,df=7,uniform_weight=.05)
    save_json(where/'reference/refit_provenance.json',{'source':str(legacy),'source_ESS':ess,'role':'discarded reference-only adaptive training; new independent final populations',
        'mixture_components':4,'native_original_target_unchanged':True,'fed_back_to_inference':False,'proposal':proposal.serialise()})
    target=load_target();target.phase='reference_refit_v2_final_frozen'
    try:
        reference=importance_reference(target,proposal,frozen,seed=20268271,batch_size=1024,min_ess=400,batches=2,workers=3,max_batches=64)
        vectors=np.full((len(reference['z']),len(target.obs.values)),np.nan)
        for i,z in enumerate(reference['z']):
            if target.space.valid(z):vectors[i]=target.predict(z)[0]
        np.savez_compressed(frozen/'native_calibration_vectors.npz',z=reference['z'],full_native_vectors=vectors,valid=np.isfinite(reference['logp']))
    finally:save_events(target,where/'reference_refit_v2_events.json.gz')
