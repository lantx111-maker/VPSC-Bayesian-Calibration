"""User-selected fixed/literature values and optimised native coefficients."""
import copy
import numpy as np
from .cases import PARAMETERS,FAMILIES


def parameter_descriptors(case):
    """Units displayed to users; DD values are already in physical native units."""
    if case['material']=='bcc':
        from .constitutive import dd_descriptors
        return dd_descriptors()
    names=list(PARAMETERS) if case['material']=='fcc' else [f'{f}_{p}' for f in FAMILIES for p in PARAMETERS]
    return [dict(name=n,label=n,unit='MPa',display_scale=case['tau_ref_MPa'],
                 constitutive_model='voce') for n in names]


def canonical_voce(values):
    tau0,tau1,h0,h1=map(float,values)
    if not np.all(np.isfinite(values)) or tau0<=0 or min(tau1,h0,h1)<0:
        raise ValueError('Voce tau0 must be positive; tau1 and hardening slopes must be nonnegative')
    tiny=1e-4*tau0
    if h1<=tiny:h1=0.
    if tau1<=tiny:return [tau0,0.,h1,h1]
    if h0<=tiny or h0<=h1:raise ValueError('For tau1>0, VPSC requires theta0>theta1 and a nonzero initial slope')
    return [tau0,tau1,h0,h1]


def parameter_settings(case):
    if 'parameter_settings' in case:return copy.deepcopy(case['parameter_settings'])
    descriptors=parameter_descriptors(case)
    names=[r['name'] for r in descriptors]
    settings=[]
    for name in names:
        descriptor=next(r for r in descriptors if r['name']==name)
        if case['material']=='bcc':
            value=case['full_parameters']['bcc'][names.index(name)]
        else:
            family,param=('fcc',name) if case['material']=='fcc' else name.split('_')
            value=case['full_parameters'][family][PARAMETERS.index(param)]
        if name in case['parameter_names']:
            j=case['parameter_names'].index(name);lo=case['lower'][j];hi=case['upper'][j];value=case['truth'][j];optimise=True
        else:
            lo=descriptor.get('lower',.5*value);hi=descriptor.get('upper',1.5*value);optimise=False
        settings.append({**descriptor,'name':name,'optimise':optimise,'value':value,'lower':lo,'upper':hi,'source':''})
    return settings


def apply_parameter_settings(case,settings):
    result=copy.deepcopy(case);expected={r['name'] for r in parameter_settings(case)}
    if {r['name'] for r in settings}!=expected or len(settings)!=len(expected):
        raise ValueError('Exactly one setting is required for each model parameter')
    if case['material']=='bcc':
        return _apply_named_groups(_apply_dd_settings(result,settings))
    result.update(parameter_names=[],truth=[],lower=[],upper=[],slope_pairs=[],ordering_limits=[])
    result['parameter_settings']=copy.deepcopy(settings)
    for row in settings:
        family,param=('fcc',row['name']) if case['material']=='fcc' else row['name'].split('_')
        value=float(row['value'])
        if not np.isfinite(value) or value<0 or (param=='tau0' and value<=0):raise ValueError('Voce tau0 must be positive; other coefficients nonnegative')
        result['full_parameters'][family][PARAMETERS.index(param)]=value
        if row['optimise']:
            lo,hi=float(row['lower']),float(row['upper'])
            if not 0<=lo<hi or (param=='tau0' and lo<=0) or not lo<=value<=hi:raise ValueError(f'Invalid bounds/value for {row["name"]}')
            result['parameter_names'].append(row['name']);result['truth'].append(value);result['lower'].append(lo);result['upper'].append(hi)
    result['groups']={}
    order=[n for n in case['parameter_names'] if n in result['parameter_names']]
    order.extend(n for n in result['parameter_names'] if n not in order)
    indices=[result['parameter_names'].index(n) for n in order]
    for key in ('parameter_names','truth','lower','upper'):result[key]=[result[key][i] for i in indices]
    for family in result['full_parameters']:
        v=result['full_parameters'][family]
        canonical_voce(v)
        n0='theta0' if family=='fcc' else family+'_theta0';n1='theta1' if family=='fcc' else family+'_theta1'
        names=result['parameter_names']
        tau1name='tau1' if family=='fcc' else family+'_tau1'
        if v[1]<=1e-4*v[0] and tau1name not in names:
            if n0 in names:raise ValueError(f'{n0} is inactive for a fixed tau1=0 linear/perfect-plastic law; fix theta0')
        elif n0 in names and n1 in names:result['slope_pairs'].append((names.index(n0),names.index(n1)))
        elif n0 in names:result['ordering_limits'].append({'index':names.index(n0),'minimum':float(np.nextafter(v[3],np.inf))})
        elif n1 in names:result['ordering_limits'].append({'index':names.index(n1),'maximum':float(np.nextafter(v[2],-np.inf))})
        ids=[j for j,n in enumerate(names) if family=='fcc' or n.startswith(family+'_')]
        if ids:result['groups'][family]=ids
    if case['material']=='fcc':
        names=result['parameter_names']
        result['groups']={g:[names.index(n) for n in ps if n in names] for g,ps in
                          {'strength':['tau0'],'saturation':['tau1'],'hardening':['theta0','theta1']}.items()}
        result['groups']={g:ids for g,ids in result['groups'].items() if ids}
    return _apply_named_groups(result)


def _apply_named_groups(case):
    """Project declared physical membership onto the selected free vector."""
    declared = case.get('mechanism_groups')
    if declared is None:
        return case
    if not isinstance(declared, dict) or not declared:
        raise ValueError('Mechanism groups must be a nonempty mapping of names to parameter lists')
    known = {row['name'] for row in case['parameter_settings']}
    seen = set()
    groups = {}
    names = case['parameter_names']
    for name, members in declared.items():
        if (not isinstance(name, str) or not name.strip()
                or not isinstance(members, (list, tuple)) or not members):
            raise ValueError('Each mechanism group requires a name and a nonempty parameter list')
        for member in members:
            if not isinstance(member, str) or member not in known:
                raise ValueError('Unknown mechanism-group parameter: ' + str(member))
            if member in seen:
                raise ValueError('Repeated mechanism-group member: ' + member)
            seen.add(member)
        selected = [names.index(member) for member in members if member in names]
        if selected:
            groups[name] = selected
    missing = set(names) - seen
    if missing:
        raise ValueError('Free parameters missing from mechanism groups: ' + ', '.join(sorted(missing)))
    case['groups'] = groups
    return case


def _apply_dd_settings(case, settings):
    from .constitutive import DD_PARAMETERS, canonical_dd
    case.update(parameter_names=[],truth=[],lower=[],upper=[],slope_pairs=[],ordering_limits=[],groups={})
    case['parameter_settings']=copy.deepcopy(settings)
    for row in settings:
        value=float(row['value']);name=row['name']
        case['full_parameters']['bcc'][DD_PARAMETERS.index(name)]=value
        if row['optimise']:
            lo,hi=float(row['lower']),float(row['upper'])
            if not np.all(np.isfinite([lo,hi,value])) or not 0<=lo<hi or not lo<=value<=hi:
                raise ValueError(f'Invalid bounds/value for {name}')
            case['parameter_names'].append(name);case['truth'].append(value)
            case['lower'].append(lo);case['upper'].append(hi)
    canonical_dd(case['full_parameters']['bcc'])
    names=case['parameter_names']
    for group,members in {'friction':['tau0_MPa','tau1_MPa','tau_decay_K','hp_coeff'],
                          'density_evolution':['k1_per_m','activation_g','drag_MPa','edot0_per_s','debris0','debris1','debris_decay_K'],
                          'initial_density':['rho_initial_per_m2','rho_debris_initial_per_m2'],
                          'interaction':['chi_forest','chi_debris','burgers_m','grain_size_m']}.items():
        ids=[names.index(n) for n in members if n in names]
        if ids:case['groups'][group]=ids
    return case
