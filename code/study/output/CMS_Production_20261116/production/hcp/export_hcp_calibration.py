"""Weighted native calibration figure sources; no new native evaluations."""
from pathlib import Path
import sys
import json
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from hcp_inference import load_target
from production_hcp import load_reference
from production_common import weighted_summary,save_json
from export_hcp import csv_file


def main():
    curves=[];parameters=[]
    for noise in [20261116,20261117]:
        for stress_only in [False,True]:
            where=HERE/('stress_only' if stress_only else 'full')/str(noise);refpath=where/'reference/frozen'
            if not (refpath/'reference_summary.json').exists() or json.loads((refpath/'reference_summary.json').read_text())['status']!='complete':continue
            target=load_target(noise,stress_only);reference=load_reference(refpath)
            valid=(reference['weights']>0)&np.all((reference['z']>=0)&(reference['z']<=1),axis=1)
            w=reference['weights'][valid];w/=w.sum();physical=target.space.physical(reference['z'][valid])*target.case['tau_ref_MPa']
            s=weighted_summary(physical,w)
            for j,name in enumerate(target.space.names):
                parameters.append({'material':'HCP12','noise_seed':noise,'observations':'stress_only' if stress_only else 'stress_texture_PTR',
                    'method':'native_reference','parameter':name,'group':name.rsplit('_',1)[0],'unit':'MPa',
                    'mean':s['mean'][j],'SD':float(np.sqrt(s['covariance'][j,j])),'q025':s['quantiles'][0,j],
                    'median':s['quantiles'][1,j],'q975':s['quantiles'][2,j],'reference_ESS':reference['summary']['ess'],
                    'qualified':True,'source':str(refpath/'reference_population.npz')})
            if stress_only:continue
            a=np.load(refpath/'native_calibration_vectors.npz');vectors=a['full_native_vectors'][valid]
            assert np.all(np.isfinite(vectors))
            stressgrid=np.linspace(target.case['strain_min'],target.case['strain_end'],target.case['stress_samples'])
            for task in target.tasks:
                sl=target.slices[task['path']];y=vectors[:,sl][:,:21]*20.;s=weighted_summary(y,w)
                gen=target.generating_responses[sl][:21]*20.;obs=target.obs.values[sl][:21]*20.
                for j,strain in enumerate(stressgrid):
                    influence=w*(y[:,j]-s['mean'][j]);mcse=float(np.sqrt(len(w)/(len(w)-1)*(influence@influence)))
                    curves.append({'material':'HCP12','task':task['name'],'strain':float(strain),'mean_MPa':s['mean'][j],
                        'latent_q025_MPa':s['quantiles'][0,j],'latent_median_MPa':s['quantiles'][1,j],'latent_q975_MPa':s['quantiles'][2,j],
                        'generating_stress_MPa':gen[j],'observed_stress_MPa':obs[j],'noise_seed':noise,
                        'mean_MCSE_MPa_delta':mcse,'reference_ESS':reference['summary']['ess'],'qualified':True,
                        'source':str(refpath/'native_calibration_vectors.npz'),'scope':'weighted all-N native reference latent calibration stress'})
    csv_file(HERE/'native_reference_calibration_curves.csv',curves);csv_file(HERE/'native_reference_physical_parameters.csv',parameters)
    save_json(HERE/'native_calibration_export_definition.json',{'calibration_curve_rows':len(curves),'physical_coefficient_rows':len(parameters),
        'native_evaluations_added':0,'quadrature':'all accepted reference importance states with normalized original native weights',
        'intervals':'pointwise latent response/physical coefficient95%credible intervals, observation noise not added'})
    print('native calibration rows',len(curves),'parameter rows',len(parameters),flush=True)


if __name__=='__main__':main()
