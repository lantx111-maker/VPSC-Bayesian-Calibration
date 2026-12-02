"""Shared configuration validation for command line and graphical workbench."""
import copy
from pathlib import Path
import numpy as np
from .cases import make_case, parameter_space, boundary


def preset_config(material='fcc', preset='smoke', full=False, executable='vpsc8'):
    if preset not in ('smoke','development','manuscript'):
        raise ValueError('Unknown preset')
    grains = {'smoke':8,'development':128 if material=='fcc' else 64,
              'manuscript':4096 if material=='fcc' else 2048}[preset]
    case = make_case(material,grains=grains,full=full)
    config = {'case':case,'executable':str(executable),'seed':20261115,'observation_seed':20261115,
              'observation_noise':True,'strategy':'proposed','beta':1.,'gp_optimise':True,
              'surrogate_steps':150,'posterior_states':32,'candidate_count':48,'exact_initialisation_budget':0,
              'prediction_specimen':'same','solver_timeout':180.,'evidence_level':preset}
    if preset=='smoke':
        config.update(pilot=8 if material=='fcc' else 12,active=2,chains=2,mcmc_steps=80,burn=20,
                      prediction_draws=8,budget_factor=None)
    elif preset=='development':
        config.update(pilot=64 if material=='fcc' else 48,active=12,chains=4,mcmc_steps=1200,burn=300,
                      prediction_draws=64,budget_factor=None,surrogate_steps=300,posterior_states=64,candidate_count=96)
    else:
        config.update(pilot=max(32,4*(len(case['truth'])+1)),active=32,chains=4,mcmc_steps=10000,burn=2500,
                      prediction_draws=128,budget_factor=10,surrogate_steps=500,posterior_states=96,candidate_count=160)
    return config


def normalise_config(config):
    config=copy.deepcopy(config);case=config['case'];d=len(case['parameter_names'])
    defaults={'pilot':max(32,4*(d+1)),'active':12,'chains':4,'mcmc_steps':1000,
              'burn':config.get('mcmc_steps',1000)//4,'prediction_draws':32,'seed':20261115,'observation_seed':20261115,
              'exact_initialisation_budget':0,'surrogate_steps':300,'posterior_states':64,'candidate_count':80,
              'budget_factor':None,'data_mode':'synthetic','curves':[],'calibration_method':'bayesian','point_budget':100}
    for key,value in defaults.items():config.setdefault(key,value)
    return config


def validate_config(config, require_executable=False,require_optimised=True):
    config=normalise_config(config)
    if config['data_mode'] not in ('synthetic','curves'):
        raise ValueError(f"Unknown control: data_mode={config['data_mode']}")
    from .parameters import apply_parameter_settings,parameter_settings,canonical_voce
    config['case']=apply_parameter_settings(config['case'],parameter_settings(config['case']))
    if config.get('data_mode')=='curves':
        from .external import prepare_curve_inputs
        config,_=prepare_curve_inputs(config)
    case = config['case']; space = parameter_space(case)
    if config['calibration_method'] not in ('bayesian','least_squares','differential_evolution','gp_ei'):
        raise ValueError('Choose a supported calibration_method')
    if config['point_budget']<4 or int(config['point_budget'])!=config['point_budget']:
        raise ValueError('point_budget must be an integer >=4')
    if require_optimised and space.d==0:raise ValueError('Select at least one parameter for optimisation, or use forward-only mode')
    if not space.valid(space.unit(case['truth'])):
        raise ValueError('Generating parameters must lie in the constrained prior')
    if case['material']=='bcc':
        from .constitutive import canonical_dd
        canonical_dd(case['full_parameters']['bcc'])
        if case['rate_exponent']!=20 or case.get('native_hardening_law')!=20:
            raise ValueError('Native DD uses IHARDLAW=20 and a fixed rate exponent n=20')
    else:
        for values in case['full_parameters'].values():
            canonical_voce(values)
    tasks = case['tasks']
    if not tasks or len({t['name'] for t in tasks})!=len(tasks):
        raise ValueError('Unique nonempty task names required')
    training = {t['path'] for t in tasks if t['role']=='calibration'}
    prediction = {t['path'] for t in tasks if t['role']=='prediction'}
    if not training or training & prediction:
        raise ValueError('Calibration and held-out paths must be nonempty/disjoint by path role')
    weights = np.asarray(case['texture_weights'],float)
    if np.any(weights<0) or not np.isclose(weights.sum(),1) or not np.all(np.isfinite(weights)):
        raise ValueError('Texture weights must sum to one')
    for t in tasks:
        boundary(t['path'],t.get('rate_per_s',case.get('macroscopic_rate_per_s',.001)))
        if t['role'] not in ('calibration','prediction') or not 1<=int(t['grains'])<=16000:
            raise ValueError('Each task requires a supported role and 1--16000 grains')
        if t['texture_id'] not in range(len(weights)) or t['kappa']<0:
            raise ValueError('Invalid texture ensemble or concentration')
    for k in range(len(weights)):
        if {t['path'] for t in tasks if t['role']=='calibration' and t['texture_id']==k} != training:
            raise ValueError('Each texture component must contain all calibration paths')
        if {t['path'] for t in tasks if t['role']=='prediction' and t['texture_id']==k} != prediction:
            raise ValueError('Each texture component must contain all held-out paths')
    if not 0<=case['strain_min']<case['strain_end'] or case['stress_samples']<1 or case['strain_steps']<3:
        raise ValueError('Invalid strain range, steps or observation count')
    if any(x<=0 or x>case['strain_end'] for x in case['texture_strains']):
        raise ValueError('Texture observation strains must lie inside the loading range')
    if case['observation_set'] not in ('stress','stress_texture','stress_texture_twin'):
        raise ValueError('Unsupported observation set')
    if case['material'] in ('fcc','bcc') and 'twin' in case['observation_set']:
        raise ValueError('The FCC/BCC benchmark has no active twinning mode')
    for key in ('stress_noise','texture_noise','twin_noise','gamma0_per_s','tau_ref_MPa'):
        if not np.isfinite(case[key]) or case[key]<=0:
            raise ValueError(f'{key} must be finite and positive')
    bayesian=config['calibration_method']=='bayesian'
    for key in (('pilot','mcmc_steps','chains','posterior_states','candidate_count','prediction_draws','surrogate_steps') if bayesian else ()):
        if key in config and (int(config[key])!=config[key] or config[key]<1):
            raise ValueError(f'{key} must be a positive integer')
    if bayesian and (config.get('chains',4)<2 or config.get('mcmc_steps',1000)<8):
        raise ValueError('At least two chains and eight iterations are required')
    if bayesian and not 0<=config.get('burn',0)<config.get('mcmc_steps',1000):
        raise ValueError('burn must be smaller than the requested chain length')
    if config.get('active',0)<0 or config.get('beta',1)<0:
        raise ValueError('Active query count and beta must be nonnegative')
    if 'initial_states' in config:
        states=np.asarray(config['initial_states'])
        if states.shape!=(config['chains'],space.d) or not all(space.valid(z) for z in states):
            raise ValueError('initial_states must contain one admissible state per chain')
    factor = config.get('budget_factor')
    if factor is not None and (not np.isfinite(factor) or factor<=0):
        raise ValueError('Budget multiplier must be positive or null')
    if config.get('exact_initialisation_budget',0) not in (0,) and config['exact_initialisation_budget']<4:
        raise ValueError('Exact initialisation requires zero or at least four objective evaluations')
    if require_executable and not Path(config['executable']).is_file():
        raise ValueError('Select or compile an existing VPSC8 executable')
    return copy.deepcopy(config)
