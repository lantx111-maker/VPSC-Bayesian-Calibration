"""Synthetic cases based on the supplied GUI/VPSC8 crystallographic inputs.

Input templates retain the LANL BSD notice. Native Bunge conventions match
vpsc_gui.app.euler_bunge_g_batch; no graphical modules are imported here.
"""
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
from .space import ParameterSpace

TEMPLATES = Path(__file__).with_name('templates')
PARAMETERS = ('tau0', 'tau1', 'theta0', 'theta1')
FAMILIES = ('basal', 'prismatic', 'pyramidal', 'twinning')


def orientations(n, seed, kappa=0.):
    if n <= 0 or kappa < 0:
        raise ValueError("Positive orientation count and nonnegative concentration required")
    rng = np.random.default_rng(seed)
    if kappa == 0:
        # Normalised four-normal quaternions sample Haar measure on SO(3).
        quat = rng.normal(size=(n,4)); quat /= np.linalg.norm(quat, axis=1)[:,None]
        euler = Rotation.from_quat(quat).as_euler('ZXZ', degrees=True)
        euler[:,[0,2]] %= 360
        return euler
    cosines = []
    while len(cosines) < n:
        u = rng.uniform(-1,1, max(8*n, 128))
        cosines.extend(u[rng.random(len(u)) < np.exp(kappa*(u*u-1))])
    return np.column_stack([rng.uniform(0,360,n), np.rad2deg(np.arccos(cosines[:n])), rng.uniform(0,360,n)])


def bunge_matrices(euler):
    # The active matrix R=g.T maps crystal poles to sample coordinates.
    return Rotation.from_euler('ZXZ', np.asarray(euler), degrees=True).as_matrix()


def texture_moments(euler, weights, material):
    r = bunge_matrices(euler)
    w = np.asarray(weights, float); w = w/w.sum()
    if material in ('fcc', 'bcc'):
        # Invariant to permutation/sign of the cubic <100> axes.
        return w@np.sum(r**4, axis=2)
    c = r[:,:,2]
    u = c[:,2]
    # Invariant to all HCP rotations about c and to reversal of its sign.
    return w@np.column_stack([.5*(3*u*u-1), (35*u**4-30*u*u+3)/8, c[:,0]**2-c[:,1]**2])


def make_case(material, grains=None, full=False, observation_set=None, seed=20261115):
    material = material.lower()
    if material not in ('fcc','bcc','hcp'):
        raise ValueError("Choose fcc, bcc or hcp")
    if material == 'fcc':
        names = list(PARAMETERS); truth = [1.,1.5,8.,.5]
        bounds = [[.5,1.5],[.3,3.],[2.,15.],[.05,2.]]
        full_parameters = {'fcc': truth}
        groups = {'strength':[0], 'saturation':[1], 'hardening':[2,3]}
        pairs = [(2,3)]
        paths = ['tension_x','shear_xy','plane_strain']
        holdout = 'plane_strain'
    elif material == 'bcc':
        from .constitutive import DD_PARAMETERS, dd_defaults, dd_descriptors
        descriptors = dd_descriptors(); defaults = dd_defaults()
        names = list(DD_PARAMETERS) if full else ['tau0_MPa', 'k1_per_m']
        truth = [defaults[name] for name in names]
        bounds = [[r['lower'], r['upper']] for name in names for r in descriptors if r['name'] == name]
        full_parameters = {'bcc': [defaults[n] for n in DD_PARAMETERS]}
        groups = {'friction': [names.index('tau0_MPa')], 'density_evolution': [names.index('k1_per_m')]}
        pairs = []
        paths = ['tension_x', 'shear_xy', 'plane_strain']
        holdout = 'plane_strain'
    else:
        full_parameters = dict(zip(FAMILIES, [[1.,1.5,8.,.5],[2.5,2.,10.,.8],[4.,3.,12.,1.],[1.8,1.,6.,.3]]))
        names = [f'{f}_{p}' for f in FAMILIES for p in PARAMETERS] if full else [
            'basal_tau0','prismatic_tau0','pyramidal_tau0','twinning_tau0','basal_theta0','twinning_theta0']
        truth, bounds = [], []
        for name in names:
            family, param = name.split('_'); j = PARAMETERS.index(param)
            value = full_parameters[family][j]; truth.append(value)
            lo, hi = ((.5,1.5) if j == 0 else ((.3,2.) if j == 1 else (.25,2.)))
            bounds.append([lo*value, hi*value])
        groups = {f:[j for j,n in enumerate(names) if n.startswith(f+'_')] for f in FAMILIES}
        pairs = [(names.index(f+'_theta0'), names.index(f+'_theta1')) for f in FAMILIES] if full else []
        paths = ['tension_x','compression_x','tension_z','shear_xy','compression_z']
        holdout = 'compression_z'
    bounds = np.asarray(bounds)
    n = grains if grains is not None else (4096 if material in ('fcc','bcc') else 2048)
    return {'schema':1, 'material':material, 'constitutive_model':'dislocation_density' if material=='bcc' else 'voce',
            'native_hardening_law':20 if material=='bcc' else 0, 'temperature_K':298.,
            'parameter_names':names, 'truth':truth,
            'lower':bounds[:,0].tolist(), 'upper':bounds[:,1].tolist(), 'slope_pairs':pairs, 'groups':groups,
            'full_parameters':full_parameters, 'tau_ref_MPa':20., 'gamma0_per_s':.001, 'macroscopic_rate_per_s':.001, 'rate_exponent':20,
            'interaction':3, 'neff':10, 'iteration_limits':[500,500,50], 'retry_iteration_limits':[2000,1000,50], 'tolerances':[.0001]*4,
            'twinning_model':'PTR' if material == 'hcp' else 'none',
            'twin_thresholds':[.81,0.], 'strain_steps':30, 'strain_end':.15, 'strain_min':.005,
            'stress_samples':31, 'texture_strains':[.05,.10,.15], 'observation_set':observation_set or (
                'stress' if material in ('fcc','bcc') else 'stress_texture_twin'),
            'stress_noise':.01, 'texture_noise':.02, 'twin_noise':.02,
            'texture_weights':[1.], 'tasks':[
                {'name':p, 'path':p, 'role':'prediction' if p == holdout else 'calibration',
                 'grains':int(n), 'texture_seed':seed, 'texture_id':0, 'kappa':0 if material in ('fcc','bcc') else 25}
                for p in paths]}


def parameter_space(case):
    space=ParameterSpace(case['parameter_names'], case['lower'], case['upper'], case['slope_pairs'],case.get('ordering_limits',[]))
    if case['material']=='bcc':
        from .constitutive import DD_PARAMETERS, canonical_dd, dd_recovery
        def model_valid(theta):
            values = dict(zip(DD_PARAMETERS,case['full_parameters']['bcc']))
            values.update(zip(case['parameter_names'], theta))
            try:
                canonical_dd(values)
                for t in case['tasks']:
                    dd_recovery(values,case.get('temperature_K',298.),t.get('rate_per_s',case.get('macroscopic_rate_per_s',.001)))
            except ValueError:
                return False
            return True
        space.model_valid=model_valid
        return space
    valid_names=set(PARAMETERS) if case['material']=='fcc' else {f'{f}_{p}' for f in FAMILIES for p in PARAMETERS}
    if set(case['parameter_names'])<=valid_names:
        def model_valid(theta):
            from .parameters import canonical_voce
            values={k:list(v) for k,v in case['full_parameters'].items()}
            for name,value in zip(case['parameter_names'],theta):
                family,param=('fcc',name) if case['material']=='fcc' else name.split('_')
                values[family][PARAMETERS.index(param)]=value
            try:
                for v in values.values():canonical_voce(v)
            except ValueError:return False
            return True
        space.model_valid=model_valid
    return space


def boundary(path, rate=.001):
    if not np.isfinite(rate) or rate<=0:raise ValueError('Imposed strain rate must be finite and positive; the path specifies its sign')
    il = np.ones((3,3), int); isc = np.zeros((3,3), int); l = np.zeros((3,3))
    control = 0
    if path in ('tension_x','compression_x','tension_y','compression_y','tension_z','compression_z'):
        axis = {'x':0,'y':1,'z':2}[path[-1]]
        sign = -1 if path.startswith('compression') else 1
        l[np.diag_indices(3)] = -.5*sign*rate; l[axis,axis] = sign*rate
        for j in range(3):
            if j != axis:
                il[j,j] = 0; isc[j,j] = 1
        for i in range(3):
            for j in range(i+1,3):
                il[i,j] = 0; isc[i,j] = isc[j,i] = 1
        control = axis+1
    elif path == 'shear_xy':
        l[0,1] = np.sqrt(3)*rate
    elif path == 'plane_strain':
        l[0,0] = np.sqrt(3)/2*rate; l[2,2] = -np.sqrt(3)/2*rate
    else:
        raise ValueError(f"Unsupported loading path: {path}")
    return {'iudot':il.tolist(), 'iscau':isc.tolist(), 'velocity_gradient_per_s':l.tolist(), 'ictrl':control}


def stage_task(case, theta, task, directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    values = {k:list(v) for k,v in case['full_parameters'].items()}
    theta = np.asarray(theta, float)
    if not parameter_space(case).valid(parameter_space(case).unit(theta)):
        raise ValueError("Parameters outside the constrained prior")
    if case['material'] == 'bcc':
        from .constitutive import DD_PARAMETERS, canonical_dd, render_dd_hardening
        native = dict(zip(DD_PARAMETERS,values['bcc']))
        native.update(zip(case['parameter_names'], map(float,theta)))
        native = canonical_dd(native)
        scale = 1.
        sx = (TEMPLATES/'BCC_DD.sx').read_text().split('*Constitutive law')[0].splitlines()
        sx.extend(render_dd_hardening(native,case.get('temperature_K',298.),
                  task.get('rate_per_s',case.get('macroscopic_rate_per_s',.001))).splitlines())
    elif case['material'] == 'fcc':
        for name,value in zip(case['parameter_names'],theta):values['fcc'][PARAMETERS.index(name)]=float(value)
        template_name = 'FCC.sx'; order = ['fcc']
    else:
        for name, value in zip(case['parameter_names'], theta):
            family, param = name.split('_'); values[family][PARAMETERS.index(param)] = float(value)
        template_name = 'HCP.sx'; order = ['prismatic','basal','pyramidal','twinning']
    if case['material'] != 'bcc':
        from .parameters import canonical_voce
        values={family:canonical_voce(v) for family,v in values.items()}
        # Voce only: native GAMD0S=1. DD instead calls SCALE_GAMD0S.
        scale = (1/case['gamma0_per_s'])**(1/case['rate_exponent'])
        sx = (TEMPLATES/template_name).read_text(errors='replace').replace('\x1a','').splitlines()
        hardening_row = 0
        for i,line in enumerate(sx):
            if 'tau0x,tau1x' in line.lower() and hardening_row < len(order):
                family = order[hardening_row]; hardening_row += 1
                sx[i] = ' '.join(f'{v*case["tau_ref_MPa"]*scale:.12g}' for v in values[family])+' 0.  tau0x,tau1x,thet0,thet1,hpfac'
                sx[i+1] = ' '.join(['1.0']*len(order))+'  hlatex(1,im),im=1,nmodes'
                sx[i-1] = f'{case["rate_exponent"]} nrsx'
    if case['material'] == 'hcp':
        for i,line in enumerate(sx):
            if 'isectw' in line.lower():
                a,b = case['twin_thresholds']; sx[i] = f'1 1 {a} {b} isectw,itwlaw,thres1,thres2'
    (directory/'crystal.sx').write_text('\n'.join(sx)+'\n')
    euler = orientations(task['grains'], task['texture_seed'], task['kappa'])
    with (directory/'texture.tex').open('w') as f:
        f.write(f'Synthetic {case["material"]} ODF; seed={task["texture_seed"]}\nHaar/quaternion or Haar-weighted basal fibre\nEqual grain weights\nB {len(euler)}\n')
        np.savetxt(f, np.column_stack([euler, np.full(len(euler),1/len(euler))]), fmt=['%.9f','%.9f','%.9f','%.12g'])
    bc = boundary(task['path'],task.get('rate_per_s',case.get('macroscopic_rate_per_s',.001))); steps = 2*int(case['strain_steps'])
    with (directory/'process.in').open('w') as f:
        f.write(f'{steps} {bc["ictrl"]} {task.get("strain_end",case["strain_end"])/steps:.12g} {case.get("temperature_K",298.):.12g} {case.get("temperature_K",298.):.12g}\n* boundary conditions\n')
        for matrix in [bc['iudot'], bc['velocity_gradient_per_s']]:
            for row in matrix:
                f.write(' '.join(str(x) for x in row)+'\n')
            f.write('* next block\n')
        for matrix in [bc['iscau'], np.zeros((3,3))]:
            for i,row in enumerate(matrix):
                f.write(' '.join(str(x) for x in row[i:])+'\n')
            f.write('* next block\n')
    text = f'''1
1
1.0
* phase 1
0 0 25
1. 1. 1.
0. 0. 0.
* texture
texture.tex
* crystal
crystal.sx
* shape
dummy
* diffraction
0
dummy
* convergence
{' '.join(map(str,case.get('tolerances',[.0001]*4)))}
{' '.join(map(str,case.get('iteration_limits',[500,500,50])))}
0 2 10 2
* input/output
0
0
0
1
* model
{case['interaction']} {case['neff']}
1 1 1
0
0
* number of processes
1
* constant velocity gradient
0
process.in
'''
    (directory/'vpsc8.in').write_text(text)
    metadata = {'boundary':bc, 'reference_shear_rate_per_s':case['gamma0_per_s'],
            'effective_normalised_voce':values,
            'solver_reference_shear_rate_per_s':1., 'resistance_scale_for_reference_rate':scale,
            'actual_increment_count':steps, 'stress_measure':'native Svm / tau_ref; positive von Mises Cauchy stress',
            'strain_measure':'integral sqrt(2/3 Ddev:Ddev) dt from native strain tensor increments; native work-conjugate Evm retained separately',
            'texture_moments':(['cubic fourth moments along sample x/y/z'] if case['material'] in ('fcc','bcc') else ['P2(c.z)','P4(c.z)','c.x^2-c.y^2']),
            'twin_observable':'PTR effective reoriented domain fraction EFFR4, not accumulated TWFR4'}
    if case['material']=='bcc':
        metadata.pop('effective_normalised_voce')
        metadata.update(effective_native_dd=native,native_hardening_law=20,
                        native_dd_units='MPa, m, s, K',solver_reference_shear_rate_per_s=None,
                        reference_rate_convention='native SCALE_GAMD0S; no Voce resistance scaling',
                        reference_shear_rate_per_s=None, rate_exponent=20,
                        density_state='per-system forest density; shared debris density; native DIS_DEN.OUT is phase averaged')
    return metadata


def numeric_table(path):
    lines = Path(path).read_text(errors='replace').splitlines()
    header = lines[0].split()
    rows = []
    for line in lines[1:]:
        try:
            row = [float(s.replace('D','E')) for s in line.split()]
        except ValueError:
            continue
        if len(row) == len(header):
            rows.append(row)
    if not rows:
        raise ValueError(f"No complete numeric rows in {path}")
    a = np.asarray(rows)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite solver output in {path}")
    return header,a


def texture_history(path, material):
    lines = Path(path).read_text().splitlines(); strain = None; records = []
    for i,line in enumerate(lines):
        if line.startswith('TEXTURE AT STRAIN'):
            strain = float(line.split('=')[1])
        match = re.match(r'^\s*B\s*(\d+)\s*$',line)
        if match and strain is not None:
            n = int(match.group(1))
            a = np.array([[float(x) for x in s.split()] for s in lines[i+1:i+1+n]])
            if a.shape != (n,4) or not np.all(np.isfinite(a)) or np.any(a[:,3] < 0) or a[:,3].sum() <= 0:
                raise ValueError("Invalid native texture block")
            records.append((strain,texture_moments(a[:,:3],a[:,3],material)))
    if not records:
        raise ValueError("No native texture snapshots")
    return np.array([r[0] for r in records]), np.array([r[1] for r in records])


def kinematic_strain(strain_tensor_voigt):
    e = np.asarray(strain_tensor_voigt, float)
    increments = np.diff(e,axis=0,prepend=np.zeros((1,6)))
    increments[:,:3] -= increments[:,:3].mean(axis=1,keepdims=True)
    return np.cumsum(np.sqrt(2/3*(np.sum(increments[:,:3]**2,axis=1)+2*np.sum(increments[:,3:]**2,axis=1))))


def response_history(raw,header,task,stress_scale):
    if task.get('response_type','equivalent')=='equivalent':
        return kinematic_strain(raw[:,2:8]),raw[:,header.index('Svm')]/stress_scale
    if not task['path'].startswith(('tension_','compression_')):
        raise ValueError('Axial response requires a uniaxial tension/compression task')
    axis={'x':0,'y':1,'z':2}[task['path'][-1]]
    column=f'SCAU{axis+1}{axis+1}'
    if column not in header:raise ValueError('Axial Cauchy stress is unavailable without the declared traction boundary conditions')
    return abs(raw[:,2+axis]),raw[:,header.index(column)]/stress_scale


def parse_response(case, directory, task=None):
    directory = Path(directory)
    header, raw = numeric_table(directory/'STR_STR.OUT')
    if 'Svm' not in header or 'Evm' not in header:
        raise ValueError("Expected plastic-strain-controlled Svm/Evm output")
    task=task or case['tasks'][0]
    strain,stress = response_history(raw,header,task,case['tau_ref_MPa'])
    if (len(strain) != 2*case['strain_steps']+1 or np.any(np.diff(strain) <= 0)
            or strain[0] > task.get('strain_min',case['strain_min'])+1e-5 or strain[-1] < task.get('strain_end',case['strain_end'])-1e-5):
        raise ValueError("Solver did not complete the required strain history")
    grid = np.asarray(task.get('observation_strain',np.linspace(case['strain_min'],case['strain_end'],case['stress_samples'])))
    if grid.min()<strain.min()-1e-10 or grid.max()>strain.max()+1e-5:raise ValueError('Observation strain grid exceeds the simulated history')
    sigma = np.interp(grid,strain,stress)
    if task.get('response_type')=='axial_force' or task.get('stress_measure')=='nominal':
        area_strain=np.asarray(task.get('nominal_area_strain',np.interp(grid,strain,raw[:,2+{'x':0,'y':1,'z':2}[task['path'][-1]]])))
        sigma*=np.exp(-area_strain)
    tstrain, tm = texture_history(directory/'TEX_PH1.OUT',case['material'])
    initial = np.atleast_2d(np.loadtxt(directory/'texture.tex',skiprows=4))
    tstrain = np.r_[0.,tstrain]
    tm = np.vstack([texture_moments(initial[:,:3],initial[:,3],case['material']),tm])
    path = (task or case['tasks'][0])['path']
    control = boundary(path)['ictrl']
    native_control = abs(raw[:,2+control-1]) if control else raw[:,header.index('Evm')]
    tstrain = np.interp(tstrain,native_control,strain)
    # VPSC's final stress-only step repeats the final texture when NWRITE=1.
    keep = np.r_[np.diff(tstrain)>1e-12,True]
    tstrain = tstrain[keep]; tm = tm[keep]
    targets = np.asarray(case['texture_strains'])
    if len(targets) and (tstrain.min() > targets.min() or tstrain.max() < targets.max()-1e-4):
        raise ValueError("Missing required texture snapshots")
    textures = np.column_stack([np.interp(targets,tstrain,tm[:,j]) for j in range(3)])
    ah, activity = numeric_table(directory/'ACT_PH1.OUT')
    twin = np.zeros(len(targets))
    if case['material'] == 'hcp':
        activity_strain = np.interp(activity[:,0],native_control,strain)
        twin = np.interp(targets,activity_strain,activity[:,ah.index('EFFR4')])
        if np.any((twin < -1e-8)|(twin > 1+1e-8)):
            raise ValueError("Invalid effective twin domain fraction")
    vector = list(sigma)
    if 'texture' in case['observation_set']:
        vector.extend(textures.ravel())
    if 'twin' in case['observation_set']:
        vector.extend(twin)
    result = {'vector':np.array(vector), 'strain':grid, 'stress':sigma, 'texture':textures, 'twin':twin,
              'activity':activity, 'native_stress':raw, 'texture_native_strain':tstrain}
    if case['material']=='bcc':
        _, density = numeric_table(directory/'DIS_DEN.OUT')
        if density.shape != (2*case['strain_steps']+1,4) or np.any(density[:,1:]<0):
            raise ValueError('Incomplete or negative native dislocation density state')
        # DIS_DEN uses 0.xxxxE+xx (four significant digits): allow the
        # independent rounding of both components and their printed sum.
        if not np.allclose(density[:,-1],density[:,1]+density[:,2],rtol=1.e-3):
            raise ValueError('Native total dislocation density does not equal forest plus debris')
        result['dislocation_density'] = density
    return result
