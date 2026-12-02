"""Qualify remaining GP-only normalizers with independent mixture refinements."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from hcp_inference import load_target
from export_hcp import checkpoint_problem
from hcp_gp_reference import batch_loglike
from production_common import StudentMixture,importance_weights,weighted_summary,save_json
from refit_hcp_reference import weighted_gaussian_components


def refit(problem,path,seed):
    archive=path.with_name(path.name+'_v1_unqualified')
    if not archive.exists():shutil.move(str(path),archive)
    path.mkdir(parents=True,exist_ok=True);start=time.perf_counter();cpu=time.process_time()
    old=np.load(archive/'gp_reference_population.npz');oldsummary=json.loads((archive/'gp_reference_summary.json').read_text())
    propfile=path/'frozen_gp_proposal.json'
    if propfile.exists():proposal=StudentMixture.from_dict(json.loads(propfile.read_text()))
    else:
        base=StudentMixture.from_dict(json.loads((archive/'frozen_gp_proposal.json').read_text()))
        rng=np.random.default_rng(seed);ids=rng.choice(len(old['z']),8192,replace=True,p=old['weights'])
        probability,means,covariances=weighted_gaussian_components(old['z'][ids],np.ones(len(ids)),clusters=8,seed=seed)
        proposal=StudentMixture(np.r_[.8*probability,.2*base.weights/base.weights.sum()],np.vstack([means,base.means]),
            np.concatenate([covariances*1.15,base.covariances]),df=7,uniform_weight=.05)
        save_json(propfile,proposal.serialise());save_json(path/'gp_adaptation.json',{'source_discarded_frozen_validation':str(archive),
            'source_ESS':oldsummary['ESS'],'native_evaluations':0,'fed_back_to_method':False,'new_final_draws_independent':True})
    zz=[];ll=[];qq=[];records=[]
    for b in range(256):
        batch=path/f'gp_batch_{b+1:02d}.npz'
        if batch.exists():a=np.load(batch);z=a['z'];lp=a['logp'];lq=a['logq']
        else:
            rng=np.random.default_rng(seed+104729*(b+1));z=proposal.sample(4096,rng);lp=batch_loglike(problem,z);lq=proposal.logpdf(z)
            np.savez_compressed(batch,z=z,logp=lp,logq=lq)
        zz.append(z);ll.append(lp);qq.append(lq);z=np.vstack(zz);lp=np.concatenate(ll);lq=np.concatenate(qq)
        w,ess,lz=importance_weights(lp,lq);s=weighted_summary(z,w);stable=False
        if b:
            half=(b+1)//2*4096;w1,e1,l1=importance_weights(lp[:half],lq[:half]);w2,e2,l2=importance_weights(lp[half:],lq[half:])
            s1=weighted_summary(z[:half],w1);s2=weighted_summary(z[half:],w2)
            discrepancy=float(np.max(abs(s1['mean']-s2['mean'])/np.sqrt(np.maximum(np.diag(s['covariance']),1e-14))))
            stable=ess>=400 and min(e1,e2)>=400/3 and abs(l1-l2)<.1 and discrepancy<.2
        else:e1=e2=0.;l1=l2=np.nan;discrepancy=None
        records.append({'batch':b+1,'n':4096,'cumulative_ESS':ess,'cumulative_logZ':lz})
        report={'status':'complete' if stable else 'extending','n':len(z),'ESS':ess,'logZ':lz,
            'logZ_MCSE_delta':float(np.sqrt(max((len(w)*(w@w)-1)/(len(w)-1),0.))),
            'half_ESS':[e1,e2],'half_logZ_difference':None if not b else abs(l1-l2),'half_mean_max_SD_discrepancy':discrepancy,
            'summary':s,'batches':records,'python_cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,
            'native_evaluations':0,'frozen_before_final_batches':True,'purpose':'independent GP-only normalizer/moment validation',
            'discarded_previous_validation':str(archive),'discarded_previous_python_CPU':oldsummary['python_cpu_seconds']}
        save_json(path/'gp_reference_summary.json',report)
        if stable:break
    np.savez_compressed(path/'gp_reference_population.npz',z=z,logp=lp,logq=lq,weights=w)
    return report


def main():
    records=[]
    for noise in [20261116,20261117]:
        target=load_target(noise)
        for strategy in ['conditional','density','joint','space_filling']:
            for seed in [17,29,43,61,89]:
                path=HERE/'full'/str(noise)/'training'/f'{strategy}_{seed}'
                for epoch in [0,12,24,36,48]:
                    gp=path/f'query_{epoch:02d}_GP_reference';s=json.loads((gp/'gp_reference_summary.json').read_text())
                    if s['status']!='complete':s=refit(checkpoint_problem(target,path,strategy,epoch),gp,noise+seed*100+epoch*10007+500001)
                    records.append({'noise':noise,'strategy':strategy,'seed':seed,'epoch':epoch,'status':s['status'],'ESS':s['ESS'],'n':s['n']})
                    save_json(HERE/'GP_refinement_progress.json',records)
                    print('GP validation',noise,strategy,seed,epoch,s['status'],s['ESS'],flush=True)


if __name__=='__main__':main()
