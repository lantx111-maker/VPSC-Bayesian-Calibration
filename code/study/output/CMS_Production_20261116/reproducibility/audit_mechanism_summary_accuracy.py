"""Read-only fixed-native-mechanism posterior accuracy audit.

The retrospective native basis, centre, covariance metric and group weights are
fixed across strategies. Importance errors are conditional on those quantities.
No native solver is imported or executed by the metric implementation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scipy.linalg import block_diag,solve_triangular
from scipy.special import logsumexp
from scipy.stats import multivariate_normal,multivariate_t


def normalised(weights):
    weights=np.asarray(weights,float)
    if weights.ndim!=1 or not np.isfinite(weights).all() or np.any(weights<0) or weights.sum()<=0:
        raise ValueError('Finite nonnegative posterior weights are required')
    return weights/weights.sum()


def summary_values(states,metric):
    u=(np.asarray(states,float)[:,metric['indices']]-metric['centre'])@metric['basis']
    return np.column_stack([u,np.sum(u*u,axis=1)])


def prepare_metrics(native_z,native_weights,groups,information,basis_overrides=None):
    z=np.asarray(native_z,float);p=normalised(native_weights)
    if z.ndim!=2 or len(z)!=len(p) or not np.isfinite(z).all():
        raise ValueError('Finite native states must match their weights')
    centre=p@z;metrics={}
    for name,indices in groups.items():
        indices=np.asarray(indices,int);matrix=np.asarray(information[name],float)
        if matrix.shape!=(len(indices),len(indices)):
            raise ValueError('Native information does not match its mechanism group')
        matrix=(matrix+matrix.T)/2;eigenvalues,basis=np.linalg.eigh(matrix)
        tolerance=1e-8*max(1.,eigenvalues[-1])
        if eigenvalues[0]<-tolerance:
            raise ValueError('Native conditional information must be positive semidefinite')
        selected=eigenvalues<=max(1.,eigenvalues[0])+tolerance
        basis=basis[:,selected]
        if basis_overrides is not None:
            override=np.asarray(basis_overrides[name],float)
            np.testing.assert_allclose(override.T@override,np.eye(basis.shape[1]),rtol=0,atol=2e-12)
            np.testing.assert_allclose(override@override.T,basis@basis.T,rtol=0,atol=2e-12)
            basis=override.copy()
        metric={'indices':indices,'centre':centre[indices].copy(),'basis':basis,
            'information':matrix,'eigenvalues':eigenvalues,'weak_rank':int(np.count_nonzero(selected)),
            'raw_weight':1/(1+max(0.,float(eigenvalues[0])))}
        psi=summary_values(z,metric);mean=p@psi;centred=psi-mean
        covariance=centred.T@(p[:,None]*centred)
        metric.update(native_summary_mean=mean,native_summary_covariance=covariance,
                      W=np.linalg.inv(covariance+1e-10*np.eye(psi.shape[1]))/psi.shape[1])
        metrics[name]=metric
    total=sum(metric['raw_weight'] for metric in metrics.values())
    if not metrics or total<=0:raise ValueError('At least one nonempty mechanism group is required')
    for metric in metrics.values():metric['omega']=metric['raw_weight']/total
    return metrics


def _norm_MCSE(delta,metric,covariance,value):
    if value>1e-14:
        gradient=metric@delta/value
        return float(np.sqrt(max(0.,float(gradient@covariance@gradient))))
    return 0. if np.max(abs(covariance))<1e-26 else None


def summary_error(native_z,native_weights,gp_z,gp_weights,metrics,shared_proposal=False):
    native_z=np.asarray(native_z,float);gp_z=np.asarray(gp_z,float)
    pn=normalised(native_weights);pg=normalised(gp_weights)
    if len(native_z)!=len(pn) or len(gp_z)!=len(pg) or min(len(pn),len(pg))<2:
        raise ValueError('State populations and weights must match with at least two rows')
    if shared_proposal and not np.array_equal(native_z,gp_z):
        raise ValueError('Common-proposal covariance requires the identical proposal rows')
    native_psi=np.concatenate([summary_values(native_z,m) for m in metrics.values()],axis=1)
    gp_psi=np.concatenate([summary_values(gp_z,m) for m in metrics.values()],axis=1)
    native_mean=np.concatenate([m['native_summary_mean'] for m in metrics.values()])
    np.testing.assert_allclose(pn@native_psi,native_mean,rtol=2e-12,atol=2e-13)
    gp_mean=pg@gp_psi;delta=gp_mean-native_mean
    influence_native=pn[:,None]*(native_psi-native_mean)
    influence_gp=pg[:,None]*(gp_psi-gp_mean)
    if shared_proposal:
        influence=influence_gp-influence_native
        covariance=len(pn)/(len(pn)-1)*(influence.T@influence)
    else:
        covariance=(len(pn)/(len(pn)-1)*(influence_native.T@influence_native)+
                    len(pg)/(len(pg)-1)*(influence_gp.T@influence_gp))
    aggregate_metric=block_diag(*[m['omega']*m['W'] for m in metrics.values()])
    aggregate=float(np.sqrt(max(0.,float(delta@aggregate_metric@delta))))
    result={'aggregate_error':aggregate,
      'aggregate_error_MCSE_delta':_norm_MCSE(delta,aggregate_metric,covariance,aggregate),
      'mean_difference':delta,'mean_difference_covariance_MC':covariance,'native_summary_mean':native_mean,
      'GP_summary_mean':gp_mean,'groups':{},
      'MCSE_scope':'Importance delta influence; conditional on the fixed native basis, centre, W and group weights',
      'population_dependence':'common known-proposal rows' if shared_proposal else 'independent native and GP importance populations'}
    start=0
    for name,metric in metrics.items():
        dimension=len(metric['native_summary_mean']);section=slice(start,start+dimension)
        shift=delta[section];value=float(np.sqrt(max(0.,float(shift@metric['W']@shift))))
        radial_SD=float(np.sqrt(metric['native_summary_covariance'][-1,-1]))
        result['groups'][name]={'error':value,'error_MCSE_delta':_norm_MCSE(shift,metric['W'],covariance[section,section],value),
          'omega':metric['omega'],'weighted_error_squared':metric['omega']*value*value,
          'location_shift_norm_unit':float(np.linalg.norm(shift[:-1])),
          'radial_moment_shift':float(shift[-1]),'radial_moment_shift_MCSE_delta':float(np.sqrt(max(0.,covariance[section,section][-1,-1]))),
          'radial_moment_shift_in_native_SD':float(shift[-1]/radial_SD) if radial_SD>0 else None,
          'native_radial_mean':float(metric['native_summary_mean'][-1]),'native_radial_SD':radial_SD,
          'native_summary_mean':native_mean[section],'GP_summary_mean':gp_mean[section],'mean_difference':shift}
        start+=dimension
    np.testing.assert_allclose(aggregate*aggregate,sum(g['weighted_error_squared'] for g in result['groups'].values()),
                               rtol=2e-12,atol=2e-14)
    return result


ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
NOISES=[20261116,20261117]
DESIGNS=[17,29,43,61,89]
METHODS=['conditional','density','joint','space_filling']
BUDGETS={'fcc':12,'bcc':24,'hcp':48}
LABELS={'conditional':'Conditional','density':'Density risk','joint':'Joint group','space_filling':'Latin hypercube'}


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


class Sources:
    def __init__(self):self.hashes={}
    def path(self,path):
        path=Path(path);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        key=str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
        if key in self.hashes:assert self.hashes[key]==digest,(key,'source changed')
        self.hashes[key]=digest
        return path
    def json(self,path):return json.loads(self.path(path).read_text())
    def npz(self,path):
        with np.load(self.path(path),allow_pickle=False) as data:return {k:data[k] for k in data.files}
    def verify(self):
        for key,digest in self.hashes.items():
            path=REPO/key if not Path(key).is_absolute() else Path(key)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,(key,'source changed during audit')


def module(path,name,sources):
    spec=importlib.util.spec_from_file_location(name,sources.path(path))
    imported=importlib.util.module_from_spec(spec);spec.loader.exec_module(imported)
    return imported


def conditional_information(jacobian,indices):
    others=[j for j in range(jacobian.shape[1]) if j not in indices]
    selected=jacobian[:,indices]
    residual=selected-jacobian[:,others]@np.linalg.pinv(jacobian[:,others],rcond=1e-8)@selected if others else selected
    return residual.T@residual


def check_known_proposal(proposal,population,probe_count=64):
    """Cross-check archived proposal log densities with independent SciPy PDFs."""
    z=np.asarray(population['z']);ids=np.unique(np.linspace(0,len(z)-1,min(probe_count,len(z)),dtype=int))
    points=z[ids];weights=normalised(proposal['weights']);uniform=float(proposal['uniform_weight']);terms=[]
    kind=proposal.get('kind','unit_coordinate_student_uniform')
    if kind=='voce_feature_student_uniform':
        valid=np.all((points>=0)&(points<=1),axis=1)
        original=points[valid].reshape(-1,4,3);coordinates=original.copy()
        lower=np.asarray(proposal['lower']).reshape(4,3)
        width=np.asarray(proposal['upper']).reshape(4,3)-lower
        theta=lower+width*original;tau1=theta[:,:,1];theta0=theta[:,:,2]
        gamma=float(proposal['gamma']);amplitude=tau1+np.asarray(proposal['fixed_theta1'])*gamma
        hardening=lambda initial:amplitude*(-np.expm1(-initial*gamma/tau1))
        hmin=hardening(lower[:,2]);hspan=hardening(lower[:,2]+width[:,2])-hmin
        coordinates[:,:,2]=(hardening(theta0)-hmin)/hspan
        coordinates=coordinates.reshape(-1,12)
        # The transform is block triangular: only these four diagonal terms
        # enter its determinant, including when tau1 changes its last row.
        derivative=width[:,2]*amplitude*gamma/tau1*np.exp(-theta0*gamma/tau1)/hspan
        log_jacobian=np.log(derivative).sum(axis=1)
    elif kind=='unit_coordinate_student_uniform':
        valid=np.ones(len(points),dtype=bool);coordinates=points;log_jacobian=np.zeros(len(points))
    else:raise ValueError('Unknown archived proposal kind: '+str(kind))
    for mass,mean,covariance in zip(weights,proposal['means'],proposal['covariances']):
        if proposal['df']=='infinity':
            density=multivariate_normal.logpdf(coordinates,mean=mean,cov=covariance)
        else:
            density=multivariate_t.logpdf(coordinates,loc=mean,shape=covariance,df=proposal['df'])
        terms.append(np.log1p(-uniform)+np.log(mass)+density)
    expected=np.full(len(points),-np.inf)
    expected[valid]=logsumexp(np.asarray(terms),axis=0)+log_jacobian
    if uniform:
        expected=np.logaddexp(expected,np.where(np.all((points>=0)&(points<=1),axis=1),np.log(uniform),-np.inf))
    if kind=='voce_feature_student_uniform':
        # Archived feature draws rejected outside the prior use the -1 atom;
        # its stored logq=0 convention is paired with exactly zero target.
        expected[np.all(points==-1,axis=1)]=0.
    saved=population['logq'][ids]
    np.testing.assert_array_equal(np.isneginf(expected),np.isneginf(saved))
    finite=np.isfinite(expected)&np.isfinite(saved)
    difference=float(np.max(abs(expected[finite]-saved[finite]))) if finite.any() else 0.
    assert difference<2e-9,('Archived known-proposal density mismatch',difference)
    return {'SciPy_logq_probe_rows':len(ids),'SciPy_logq_probe_max_error':difference,'proposal_kind':kind}


def reference_for(material,noise,sources):
    if material=='fcc':
        base=ROOT/f'production/fcc/noise_{noise}';folder=base/'continuous_reference'
    elif material=='bcc':
        base=ROOT/f'production/bcc/observation_{noise}';folder=ROOT/f'production/bcc/reference_{noise}'
    else:
        base=ROOT/f'production/hcp/full/{noise}';folder=base/'reference/frozen'
    case=sources.json(base/'case.json');observation=sources.npz(base/'observations.npz')
    manifest=sources.json(base/'observation_manifest.json');population=sources.npz(folder/'reference_population.npz')
    report=sources.json(folder/'reference_summary.json')
    proposal_check=check_known_proposal(sources.json(folder/'frozen_reference_proposal.json'),population)
    assert report['status']=='complete' and report['ess']>=400
    logw=population['logp']-population['logq'];assert not np.isnan(logw).any()
    p=np.exp(logw-logsumexp(logw));np.testing.assert_allclose(p,population['weights'],rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(1/(p@p),report['ess'],rtol=2e-12,atol=1e-9)
    tasks=[t for t in case['tasks'] if t['role']=='calibration']
    assert len(case['texture_weights'])==1 and case['texture_weights'][0]==1
    assert [t['path'] for t in tasks]==list(manifest['slices'])
    return {'case':case,'observation':observation,'manifest':manifest,'population':population,'weights':p,
            'summary':report,'base':base,'reference_folder':folder,'tasks':tasks,'proposal_check':proposal_check}


def fcc_information(reference,noise,sources,bank):
    case=reference['case'];base=reference['base'];manifest=reference['manifest']
    records=sources.json(base/'native_validation/refinement_and_texture_checks.json')
    candidates={tuple(record['unit_state']) for record in records if record['state']=='inferred_reference_mean'}
    assert len(candidates)==1
    state=np.asarray(next(iter(candidates)));lower=np.asarray(case['lower']);width=np.asarray(case['upper'])-lower
    keys=[]
    def prediction(z):
        theta=lower+np.asarray(z)*width;result=[]
        for task in reference['tasks']:
            payload={'adapter':3,'adapter_sha256':manifest['adapter_sha256'],
              'executable':manifest['executable_sha256'],'templates':manifest['templates_sha256'],
              'case':case,'theta':theta.tolist(),'task':task}
            key=hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()
            if key not in bank:raise KeyError('Archived native FCC FD response is missing; no native fallback: '+key)
            keys.append(key);result.extend(bank[key])
        return np.asarray(result)
    columns=[]
    for j in range(len(state)):
        hi=state.copy();lo=state.copy();hi[j]=min(1.,state[j]+.006);lo[j]=max(0.,state[j]-.006)
        columns.append((prediction(hi)-prediction(lo))/(hi[j]-lo[j]))
    J=np.stack(columns,axis=-1)
    A=solve_triangular(np.linalg.cholesky(reference['observation']['covariance']),J,lower=True)
    saved=[r for r in sources.json(base/'native_validation/native_conditional_information.json')
           if r['state']=='inferred_reference_mean' and r['unit_step']==.006]
    assert len(saved)==1
    np.testing.assert_allclose(np.linalg.svd(A,compute_uv=False),saved[0]['singular_values'],rtol=1e-11,atol=1e-10)
    information={};errors={}
    for name,indices in case['groups'].items():
        information[name]=conditional_information(A,indices)
        eigen=np.linalg.eigvalsh(information[name]);target=np.asarray(saved[0]['group_conditional_eigenvalues'][name])
        np.testing.assert_allclose(eigen,target,rtol=1e-11,atol=1e-10)
        errors[name]=float(np.max(abs(eigen-target)))
    provenance={'predefined_state':'archived inferred_reference_mean','unit_FD_step':.006,
      'unit_states':[state],'history_cache_keys':keys,'verified_saved_conditional_eigenvalue_max_error':errors,
      'native_calls':0,'native_J_recovered_from':'hash-verified compact observation-vector bank'}
    return information,provenance,{'native_whitened_J':A,'native_unit_state':state}


def stored_information(material,reference,noise,sources):
    if material=='bcc':
        arrays=sources.npz(ROOT/'production/bcc/GP_native_Jacobian_comparison.npz')
        states=['posterior_median_representative','posterior_rho10_representative','posterior_rho90_representative']
        stems=[f'{noise}__{state}__step0.02' for state in states]
        J_keys=[stem+'__native_whitened' for stem in stems]
        state_keys=[stem+'__unit_state' for stem in stems]
        saved_key=lambda stem,name:stem+'__'+name+'__native_information'
        step=.02
    else:
        arrays=sources.npz(ROOT/'production/hcp/GP_native_jacobian_audit_arrays.npz')
        states=['native_data_fit_1','native_data_fit_2'];stems=[f'noise{noise}_fit{i}' for i in [1,2]]
        J_keys=[stem+'_native_whitened_J' for stem in stems]
        state_keys=[stem+'_unit_state' for stem in stems]
        saved_key=lambda stem,name:stem+'_'+name+'_native_conditional_information'
        step=.012
    information={name:np.zeros((len(indices),len(indices))) for name,indices in reference['case']['groups'].items()}
    errors=[];retained={}
    for stem,jkey,skey in zip(stems,J_keys,state_keys):
        J=arrays[jkey];retained[jkey]=J;retained[skey]=arrays[skey]
        for name,indices in reference['case']['groups'].items():
            matrix=conditional_information(J,indices);saved=arrays[saved_key(stem,name)]
            np.testing.assert_allclose(matrix,saved,rtol=1e-10,atol=1e-10)
            errors.append(float(np.max(abs(matrix-saved))));information[name]+=matrix/len(stems)
    return information,{'predefined_states':states,'unit_FD_step':step,
        'averaging':'Arithmetic mean of per-state native conditional information; Jacobians are projected before averaging',
        'unit_states':[arrays[key] for key in state_keys],
        'saved_conditional_information_max_error':max(errors),'native_calls':0},retained


def gp_folder(material,noise,design,strategy):
    if material=='fcc':return ROOT/f'production/fcc/noise_{noise}/design_{design}/{strategy}'
    if material=='bcc':return ROOT/f'production/bcc/designs_{noise}/seed{design}_{strategy}'
    return ROOT/f'production/hcp/full/{noise}/training/{strategy}_{design}'


def gp_population(material,noise,design,strategy,reference,sources,evaluator,gp_class):
    folder=gp_folder(material,noise,design,strategy);epoch=BUDGETS[material]
    task_names=[task['name'] for task in reference['tasks']]
    added=0
    for task in task_names:
        path=sources.path(folder/f'query_{epoch:02d}_{task}_gp.npz')
        with np.load(path,allow_pickle=False) as a:added+=len(a['x'])-{'fcc':16,'bcc':28,'hcp':52}[material]
    assert added==epoch,(material,noise,design,strategy,added)
    if material=='hcp':
        where=folder/'query_48_GP_reference';summary=sources.json(where/'gp_reference_summary.json')
        proposal=sources.json(where/'frozen_gp_proposal.json')
        assert summary['status']=='complete' and summary['ESS']>=400
        population=sources.npz(where/'gp_reference_population.npz')
        proposal_check=check_known_proposal(proposal,population)
        z=population['z'];logw=population['logp']-population['logq'];assert not np.isnan(logw).any()
        weights=np.exp(logw-logsumexp(logw));np.testing.assert_allclose(weights,population['weights'],rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(1/(weights@weights),summary['ESS'],rtol=2e-12,atol=1e-8)
        eligible=np.flatnonzero(weights>0)
        ids=eligible[np.unique(np.linspace(0,len(eligible)-1,min(64,len(eligible)),dtype=int))]
        checked=evaluator.saved_gp_mean_log_density(folder,epoch,task_names,z[ids],
            reference['observation']['values'],reference['observation']['covariance'],gp_class)
        np.testing.assert_allclose(checked,population['logp'][ids],rtol=0,atol=2e-9)
        return z,weights,{'GP_ESS':summary['ESS'],'GP_population_N':len(z),'GP_log_density_probe_rows':len(ids),
          'GP_log_density_probe_max_error':float(np.max(abs(checked-population['logp'][ids]))),
          'proposal_check':proposal_check,
          'source':str((where/'gp_reference_population.npz').relative_to(ROOT)),
          'known_proposal':'independent frozen GP importance proposal','shared_native_proposal_rows':False}
    z=reference['population']['z'];approximate=evaluator.saved_gp_mean_log_density(folder,epoch,task_names,z,
        reference['observation']['values'],reference['observation']['covariance'],gp_class)
    logw=approximate-reference['population']['logq'];weights=np.exp(logw-logsumexp(logw))
    qualified=evaluator.common_proposal_metrics(reference['population']['logp'],approximate,
                                               reference['population']['logq'],reference['weights'])
    assert qualified['KL_reliable'] and qualified['surrogate_IS_ESS']>=400,(material,noise,design,strategy)
    return z,weights,{'GP_ESS':qualified['surrogate_IS_ESS'],'GP_population_N':len(z),
      'source':str(reference['reference_folder'].relative_to(ROOT)),
      'known_proposal':'same frozen known proposal population as native reference; GP target separately reweighted',
      'shared_native_proposal_rows':True}


def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def method_summaries(rows):
    answer=[]
    for material in ['fcc','bcc','hcp']:
        for strategy in METHODS:
            group=[r for r in rows if r['material']==material and r['strategy']==strategy]
            if not group:continue
            assert len(group)==10
            values=np.asarray([r['mechanism_summary_error'] for r in group])
            standard_errors=[r['mechanism_summary_error_MCSE_delta'] for r in group if r['mechanism_summary_error_MCSE_delta'] is not None]
            answer.append({'material':material,'strategy':strategy,'paired_design_noise_records':len(group),
              'median':float(np.median(values)),'minimum':float(values.min()),'maximum':float(values.max()),
              'conditional_MCSE_median':float(np.median(standard_errors)) if standard_errors else None,
              'conditional_MCSE_maximum':max(standard_errors) if standard_errors else None})
    return answer


def run(materials):
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.dont_write_bytecode=True
    def forbidden(*args,**kwargs):raise AssertionError('External/native subprocess calls are forbidden in this read-only audit')
    subprocess.Popen=forbidden
    sources=Sources();sources.path(Path(__file__))
    evaluator=module(ROOT/'production/bcc/offline_gp_metrics.py','mechanism_offline_gp',sources)
    gp_class=module(REPO/'VPSC-GUI-main/src/vpsc_opt/gp.py','mechanism_frozen_gp',sources).BlockGP
    destination=ROOT/'verification/mechanism_summary_accuracy';destination.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();cpu=time.process_time();aggregate_rows=[];group_rows=[];details={};metric_records={}
    guarded=[ROOT/'reproducibility/production_common.py',REPO/'VPSC-GUI-main/src/vpsc_opt/solver.py']
    guarded.extend(path for material in materials for path in (ROOT/'production'/material).glob('*.csv'))
    source_guard_before={str(path.relative_to(REPO)):hashlib.sha256(path.read_bytes()).hexdigest() for path in guarded}
    bank=None
    if 'fcc' in materials:
        library=sources.npz(ROOT/'production/fcc/compact_native_response_vectors.npz')
        bank=dict(zip(library['cache_keys'],library['native_vectors']))
    for material in materials:
        for noise in NOISES:
            reference=reference_for(material,noise,sources)
            if material=='fcc':information,basis_provenance,native_arrays=fcc_information(reference,noise,sources,bank)
            else:information,basis_provenance,native_arrays=stored_information(material,reference,noise,sources)
            z=reference['population']['z'];pn=reference['weights']
            metrics=prepare_metrics(z,pn,reference['case']['groups'],information)
            metric_id=material+'_'+str(noise);metric_records[metric_id]={'groups':metrics,'basis_provenance':basis_provenance,
                'native_reference_ESS':reference['summary']['ess'],'native_population_N':len(z),
                'native_proposal_check':reference['proposal_check'],
                'predefinition':'One native basis/centre/metric/group-weight set per material and noise, fixed before strategy comparisons',
                'MCSE_scope':'Conditional on the fixed native information/basis, centre, W and omega; no basis/metric estimation uncertainty included'}
            save_json(destination/(metric_id+'_fixed_metric.json'),metric_records[metric_id])
            metric_arrays=dict(native_arrays)
            for name,metric in metrics.items():
                for key in ['indices','centre','basis','information','eigenvalues','native_summary_mean','native_summary_covariance','W']:
                    metric_arrays[name+'__'+key]=metric[key]
                metric_arrays[name+'__omega']=np.array(metric['omega'])
            np.savez_compressed(destination/(metric_id+'_fixed_metric.npz'),**metric_arrays)
            for design in DESIGNS:
                for strategy in METHODS:
                    zg,pg,provenance=gp_population(material,noise,design,strategy,reference,sources,evaluator,gp_class)
                    result=summary_error(z,pn,zg,pg,metrics,shared_proposal=(material!='hcp'))
                    identifier=f'{material}_{noise}_{design}_{strategy}'
                    aggregate_rows.append({'material':material,'noise_seed':noise,'design_seed':design,'strategy':strategy,
                      'free_parameters':len(reference['case']['parameter_names']),'additional_histories':BUDGETS[material],
                      'mechanism_summary_error':result['aggregate_error'],
                      'mechanism_summary_error_MCSE_delta':result['aggregate_error_MCSE_delta'],
                      'native_reference_ESS':reference['summary']['ess'],'GP_reference_ESS':provenance['GP_ESS'],
                      'native_population_N':len(z),'GP_population_N':len(zg),'fixed_native_metric_id':metric_id,
                      'MCSE_scope':result['MCSE_scope'],'population_dependence':result['population_dependence'],
                      'native_calls':0})
                    for name,group in result['groups'].items():
                        group_rows.append({'material':material,'noise_seed':noise,'design_seed':design,'strategy':strategy,
                          'group':name,'weak_rank':metrics[name]['weak_rank'],'omega':group['omega'],
                          'summary_error':group['error'],'summary_error_MCSE_delta':group['error_MCSE_delta'],
                          'weighted_error_squared':group['weighted_error_squared'],
                          'location_shift_norm_unit':group['location_shift_norm_unit'],
                          'radial_moment_shift':group['radial_moment_shift'],
                          'radial_moment_shift_MCSE_delta':group['radial_moment_shift_MCSE_delta'],
                          'radial_moment_shift_in_native_SD':group['radial_moment_shift_in_native_SD'],
                          'native_radial_mean':group['native_radial_mean'],'native_radial_SD':group['native_radial_SD'],
                          'fixed_native_metric_id':metric_id,'MCSE_scope':result['MCSE_scope']})
                    details[identifier]={'GP_provenance':provenance,'result':result}
                    print(identifier,'mechanism_summary_error',result['aggregate_error'],'MCSE',result['aggregate_error_MCSE_delta'],flush=True)
            save_json(destination/'progress.json',{'completed_records':len(aggregate_rows),'last_completed_metric':metric_id,
              'requested_materials':materials,'status':'running','native_calls':0})
    assert len(aggregate_rows)==40*len(materials)
    assert all(r['fixed_native_metric_id']==r['material']+'_'+str(r['noise_seed']) for r in aggregate_rows)
    source_guard={str(path.relative_to(REPO)):hashlib.sha256(path.read_bytes()).hexdigest() for path in guarded}
    assert source_guard==source_guard_before,'A guarded case CSV or live source changed during this audit'
    sources.verify()
    summaries=method_summaries(aggregate_rows)
    write_csv(destination/'per_run.csv',aggregate_rows);write_csv(destination/'per_group.csv',group_rows);write_csv(destination/'method_summary.csv',summaries)
    noise_summaries=[]
    for material in materials:
        for noise in NOISES:
            for method in METHODS:
                selected=[r for r in aggregate_rows if r['material']==material and r['noise_seed']==noise and r['strategy']==method]
                values=[r['mechanism_summary_error'] for r in selected];assert len(values)==5
                noise_summaries.append({'material':material,'noise_seed':noise,'strategy':method,'designs':5,
                  'median':float(np.median(values)),'minimum':min(values),'maximum':max(values)})
    write_csv(destination/'noise_method_summary.csv',noise_summaries)
    text=[r'\begin{table}[tbp]\centering\small'+'\n'+
      r'\caption{Median realised error in fixed native-mechanism location/spread summaries over the ten paired design/noise records. Each noise uses one native conditional basis, centre, covariance metric and group-weight set for all strategies. Individual conditional integration standard errors and observed ranges are supplied in the calculation data.}\label{supp:tab:mechanismaccuracy}'+'\n'+
      r'\begin{tabularx}{\linewidth}{@{}lYYYY@{}}\toprule Material & Conditional & Density risk & Joint group & Latin hypercube\\\midrule'+'\n']
    for material in materials:
        group={r['strategy']:r for r in summaries if r['material']==material}
        text.append(material.upper()+' & '+' & '.join(f"{group[method]['median']:.4g}" for method in METHODS)+r'\\'+'\n')
    text.append(r'\bottomrule\end{tabularx}\end{table}'+'\n')
    (destination/'mechanism_accuracy_summary.tex').write_text(''.join(text))
    report={'status':'complete','native_calls':0,'read_only_scientific_inputs':True,'material_count':len(materials),
      'per_run_records':len(aggregate_rows),'per_group_records':len(group_rows),
      'metric_definition':'D = sqrt(sum_g omega_g DeltaE[psi_g]^T W_g DeltaE[psi_g]); psi_g=[E_g^T(z_g-mu_native_g), norm(E_g^T(z_g-mu_native_g))^2]',
      'fixed_metric_definition':'Native summary covariance +1e-10I, inverted and divided by weak_rank+1; omega proportional to1/(1+max(lambda_min_native,0))',
      'basis_definitions':{'fcc':'inferred native-reference mean, native finite-difference step0.006',
          'bcc':'average native conditional information at3posterior-supported states, finite-difference step0.02',
          'hcp':'average native conditional information at2data-only native-fit states, finite-difference step0.012'},
      'MCSE_scope':'Delta-influence approximation conditional on the fixed native basis/information, centre, covariance metric and omega. Common known-proposal covariance for FCC/BCC; independent native/GP importance covariance for HCP.',
      'native_basis_used_by_actual_campaign':False,'selection':'All2noises x5designs x4strategies for each requested material; final budgets only',
      'fixed_metrics':metric_records,'runs':details,'method_summaries':summaries,'noise_method_summaries':noise_summaries,
      'source_sha256':sources.hashes,'guarded_case_CSV_and_live_source_hashes_before':source_guard_before,
      'guarded_case_CSV_and_live_source_hashes_after':source_guard,'guarded_inputs_unchanged':True,
      'wall_seconds':time.perf_counter()-started,'Python_CPU_seconds':time.process_time()-cpu}
    save_json(destination/'audit.json',report)
    save_json(destination/'progress.json',{'status':'complete','completed_records':len(aggregate_rows),'native_calls':0})
    print('Completed fixed-native-mechanism accuracy audit:',len(aggregate_rows),'runs,',len(group_rows),'group records; native calls0',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materials',nargs='+',choices=['fcc','bcc','hcp'],default=['fcc','bcc','hcp'])
    arguments=parser.parse_args();run(arguments.materials)
