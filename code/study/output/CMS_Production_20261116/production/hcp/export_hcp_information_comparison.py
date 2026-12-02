"""Importance influence MCSE for full-versus-stress means and SD ratios."""
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np
from export_hcp import csv_file
from production_common import save_json


def moments(z,w):
    w=w/w.sum();mu=w@z;v=w@((z-mu)**2)
    mean_if=w[:,None]*(z-mu)
    logsd_if=.5*w[:,None]*((z-mu)**2/v-1)
    return mu,v,mean_if,logsd_if


def main():
    from prepare_hcp import make_config
    from vpsc_opt.cases import parameter_space
    rows=[]
    for noise in [20261116,20261117]:
        paths=[HERE/k/str(noise)/'reference/frozen' for k in ['full','stress_only']]
        if any(not (p/'reference_summary.json').exists() or json.loads((p/'reference_summary.json').read_text())['status']!='complete' for p in paths):continue
        a,b=[np.load(p/'reference_population.npz') for p in paths];space=parameter_space(make_config(noise)['case'])
        # Prior-invalid states have zero weight. Their physical sentinel values
        # are finite and never contribute to an influence or normalized moment.
        x=space.physical(a['z'])*20.;y=space.physical(b['z'])*20.
        mf,vf,imf,isf=moments(x,a['weights']);ms,vs,ims,iss=moments(y,b['weights'])
        paired=a['z'].shape==b['z'].shape and np.array_equal(a['z'],b['z']) and np.array_equal(a['logq'],b['logq'])
        if paired:
            f=len(x)/(len(x)-1);mean_se=np.sqrt(f*np.sum((imf-ims)**2,axis=0));logratio_se=np.sqrt(f*np.sum((isf-iss)**2,axis=0))
        else:
            mean_se=np.sqrt(len(x)/(len(x)-1)*np.sum(imf**2,axis=0)+len(y)/(len(y)-1)*np.sum(ims**2,axis=0))
            logratio_se=np.sqrt(len(x)/(len(x)-1)*np.sum(isf**2,axis=0)+len(y)/(len(y)-1)*np.sum(iss**2,axis=0))
        ratio=np.sqrt(vf/vs)
        for j,name in enumerate(space.names):
            rows.append({'material':'HCP12','noise_seed':noise,'parameter':name,'family':name.rsplit('_',1)[0],
                'full_mean_MPa':mf[j],'stress_mean_MPa':ms[j],'mean_full_minus_stress_MPa':mf[j]-ms[j],
                'mean_difference_IS_MCSE_delta_MPa':mean_se[j],'full_SD_MPa':np.sqrt(vf[j]),'stress_SD_MPa':np.sqrt(vs[j]),
                'SD_full_over_stress':ratio[j],'SD_ratio_IS_MCSE_delta':ratio[j]*logratio_se[j],
                'SD_ratio_MC95_lower':ratio[j]*np.exp(-1.96*logratio_se[j]),'SD_ratio_MC95_upper':ratio[j]*np.exp(1.96*logratio_se[j]),
                'sampling_measure':'paired common frozen-proposal rows' if paired else 'independent frozen reference populations',
                'interpretation':'Monte Carlo uncertainty on posterior-width/mean comparison, distinct from parameter credible intervals',
                'full_source':str(paths[0]/'reference_population.npz'),'stress_source':str(paths[1]/'reference_population.npz')})
    csv_file(HERE/'observation_information_comparison.csv',rows)
    save_json(HERE/'observation_information_MCSE_definition.json',{'rows':len(rows),
        'log_SD_influence':'.5 w_i*((x_i-mu)^2/variance-1), normalized self-normalized IS influence',
        'mean_influence':'w_i*(x_i-mu)',
        'paired_variance':'N/(N-1) sum_i (IF_full_i-IF_stress_i)^2 when original z/q rows are identical',
        'independent_variance':'sum of separately estimated influence variances for different frozen proposal populations',
        'ratio_interval':'ratio*exp(+-1.96 MCSE(log ratio)); normal delta-method Monte Carlo interval',
        'native_evaluations_added':0})
    print('observation comparison rows',len(rows),flush=True)


if __name__=='__main__':main()
