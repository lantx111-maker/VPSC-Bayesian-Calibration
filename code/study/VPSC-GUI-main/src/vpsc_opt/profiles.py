"""Progressive mechanism-identification inputs for FCC3, BCC6 and HCP12."""
from .cases import FAMILIES, PARAMETERS
from .parameters import parameter_settings, apply_parameter_settings
from .validation import preset_config, validate_config


def progressive_config(material, preset='development', executable='vpsc8', grains=None):
    """Build a continuous Bayesian case with complete fixed/free input rows.

    The model assignments are FCC Voce, BCC forest/debris density and HCP
    Voce/PTR. The dimensions refer to free coefficients, including the BCC
    initial forest density. Existing general-purpose presets are unchanged.
    """
    material = str(material).lower()
    if material not in ('fcc', 'bcc', 'hcp'):
        raise ValueError('Choose fcc, bcc or hcp')
    config = preset_config(material, preset, full=True, executable=executable)
    case = config['case']
    if grains is not None:
        if isinstance(grains, bool) or int(grains) != grains or not 1 <= grains <= 16000:
            raise ValueError('grains must be an integer between 1 and 16000')
        for task in case['tasks']:
            task['grains'] = int(grains)
    if material == 'fcc':
        bounds = {'tau0': (.75, 1.25), 'tau1': (.75, 2.25), 'theta0': (4., 12.)}
        membership = {'strength': ['tau0'], 'hardening': ['tau1', 'theta0', 'theta1']}
    elif material == 'bcc':
        bounds = {'tau0_MPa': (40., 80.), 'k1_per_m': (1.e8, 2.e8),
                  'rho_initial_per_m2': (2.5e9, 1.e10), 'activation_g': (.0025, .006),
                  'chi_debris': (.04, .14), 'debris0': (140., 420.)}
        membership = {
            'friction': ['tau0_MPa', 'tau1_MPa', 'tau_decay_K', 'hp_coeff', 'grain_size_m'],
            'forest': ['k1_per_m', 'rho_initial_per_m2', 'activation_g', 'chi_forest',
                       'drag_MPa', 'edot0_per_s', 'burgers_m'],
            'debris': ['chi_debris', 'debris0', 'rho_debris_initial_per_m2',
                       'debris1', 'debris_decay_K'],
        }
    else:
        bounds = {}
        for family in FAMILIES:
            for index, parameter in enumerate(PARAMETERS[:3]):
                value = case['full_parameters'][family][index]
                lower, upper = (.75, 1.25) if index == 0 else (.5, 1.5)
                bounds[family + '_' + parameter] = (lower * value, upper * value)
        membership = {family: [family + '_' + parameter for parameter in PARAMETERS]
                      for family in FAMILIES}
    case['mechanism_groups'] = membership
    settings = parameter_settings(case)
    for row in settings:
        row['optimise'] = row['name'] in bounds
        row['source'] = 'Prescribed virtual benchmark input'
        if row['optimise']:
            row['lower'], row['upper'] = bounds[row['name']]
    case = apply_parameter_settings(case, settings)
    case['stress_samples'] = 21
    case['stress_noise'] = .4 if material == 'bcc' else .16
    case['texture_noise'] = case['twin_noise'] = .05
    config.update(case=case, calibration_method='bayesian',
                  study_profile={'name': material.upper() + str(len(case['parameter_names'])),
                                 'free_parameters': len(case['parameter_names']),
                                 'purpose': 'Conditional mechanism information and active Bayesian inference',
                                 'parameterisation': 'Continuous bounded native coefficients'})
    if preset != 'smoke':
        config['pilot'] = max(config['pilot'], 8 * (len(case['parameter_names']) + 1))
        config['active'] = max(config['active'], 4 * len(case['parameter_names']))
    return validate_config(config)
