"""Two-stage importance/resampling reverse-KL uncertainty, validation only."""
from pathlib import Path
import json
import numpy as np


def two_stage_reverse_kl(delta,resampled_GP_weights,GP_population_size,native_logZ,GP_logZ,native_logZ_MCSE):
    delta=np.asarray(delta,float);weights=np.asarray(resampled_GP_weights,float);N=int(GP_population_size);M=len(delta)
    if M<2 or N<2 or weights.shape!=delta.shape or not np.all(np.isfinite(delta)):raise ValueError('Finite matching resampled data required')
    mean=float(delta.mean());term=weights*(delta-mean-1.)**2
    gp_raw=float(N/(N-1)*(term.mean()-1/N));conditional=float(delta.var(ddof=1)/M)
    native=float(native_logZ_MCSE**2);used=max(gp_raw,0.);total=used+conditional+native
    return {'reverse_KL':mean+float(native_logZ)-float(GP_logZ),'mean_loglike_difference_GP_minus_native':mean,
        'GP_importance_variance_raw':gp_raw,'GP_importance_variance_used':used,
        'GP_importance_variance_estimate_negative':bool(gp_raw<0),'GP_variance_estimator_resampling_MCSE_plugin':float(N/(N-1)*term.std(ddof=1)/np.sqrt(M)),
        'conditional_resampling_variance':conditional,'independent_native_logZ_variance':native,
        'total_variance_delta':total,'total_MCSE_delta':float(np.sqrt(total)),
        'conditional_resampling_MCSE_only':float(np.sqrt(conditional)),'total_MCSE_reliable':bool(gp_raw>=0 and np.isfinite(total)),
        'draws':M,'GP_population_size':N,
        'GP_variance_formula':'N/(N-1)[mean_i~w(w_i*(delta_i-delta_bar-1)^2)-1/N]',
        'negative_GP_variance_policy':'retain raw negative estimate and reliability flag; floor only variance sum atzero; do not call negative-estimate total MCSE reliable',
        'uncertainty_scope':'first-order GP-IS influence plus conditional iid posterior-resampling variance plus independent native log-normalizer variance; finite-resample plug-in estimator'}


def export_primary():
    import sys
    HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]/'reproducibility'))
    from production_common import save_json
    from export_hcp import csv_file
    rows=[]
    for noise in [20261116,20261117]:
        where=HERE/'full'/str(noise);training=where/'training/conditional_17';gdir=training/'query_48_GP_reference'
        check=training/'query_48_original_GPposterior_validation.npz';nfile=where/'reference/frozen/reference_summary.json'
        if not check.exists() or not nfile.exists():continue
        n=json.loads(nfile.read_text());g=json.loads((gdir/'gp_reference_summary.json').read_text())
        if n['status']!='complete' or g['status']!='complete':continue
        a=np.load(check);population=np.load(gdir/'gp_reference_population.npz');ids=a['reference_indices']
        np.testing.assert_allclose(population['z'][ids],a['unit_states'],rtol=0,atol=0)
        result=two_stage_reverse_kl(a['loglike_difference'],population['weights'][ids],len(population['z']),n['logZ'],g['logZ'],n['logZ_MCSE_delta'])
        result['KL_reverse_reliable']=bool(result['total_MCSE_reliable'] and g['ESS']>=400 and n['ess']>=400)
        result['native_reference_ESS']=n['ess'];result['GP_reference_ESS']=g['ESS'];result['GP_and_native_integration_populations_independent']=True
        result['sources']={'GP_reference':str(gdir),'native_reference':str(nfile.parent),'original_GPposterior_evaluation':str(check)}
        save_json(training/'query_48_reverse_KL_two_stage_uncertainty.json',result)
        rows.append({'material':'HCP12','noise_seed':noise,'strategy':'conditional','design_seed':17,'additional_histories':48,
            'KL_GPmean_to_native':result['reverse_KL'],'KL_GPmean_to_native_MCSE':result['total_MCSE_delta'],
            'qualified':result['KL_reverse_reliable'],'native_ESS':n['ess'],'GP_ESS':g['ESS'],'original_evaluation_draws':len(ids),
            'source':str(training/'query_48_reverse_KL_two_stage_uncertainty.json')})
    csv_file(HERE/'primary_reverse_KL.csv',rows)
    print('primary reverse KL rows',len(rows),flush=True)


if __name__=='__main__':export_primary()
