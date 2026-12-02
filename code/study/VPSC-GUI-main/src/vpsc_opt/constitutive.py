"""Native VPSC8 density-law metadata and an independent state-update oracle.

The external solver remains the forward model. These small functions audit the
unmodified UPDATE_CRSS_DD (17/JUL/2022), not a replacement integrator. Native
units are MPa, m, s, K; see LANL VPSC_code/ex12_dd/SS_sys.SX and vpsc8sub.for.
The BCC example transfers that law to the twelve ex04_BCC {110}<111> systems;
its coefficients are synthetic verification inputs, not a calibrated Fe model.
"""
import numpy as np


# name, label, unit, default, lower, upper, strictly positive
DD_COEFFICIENTS = (
    ('tau0_MPa', 'Lattice friction tau0', 'MPa', 60., 40., 80., True),
    ('k1_per_m', 'Forest generation k1', 'm^-1', 1.5e8, 1.e8, 2.e8, False),
    ('rho_initial_per_m2', 'Initial density per slip system', 'm^-2', 5.e9, 0., 1.e10, False),
    ('rho_debris_initial_per_m2', 'Initial debris density', 'm^-2', 1.e11, 5.e10, 2.e11, True),
    ('chi_forest', 'Forest interaction chi', '1', .35, .1, .6, False),
    ('chi_debris', 'Debris interaction chi', '1', .086, 0., .2, False),
    ('burgers_m', 'Burgers magnitude', 'm', 2.48e-10, 2.e-10, 3.e-10, True),
    ('activation_g', 'Normalized activation energy', '1', .0038, .002, .008, True),
    ('drag_MPa', 'Recovery drag stress', 'MPa', 300., 100., 600., True),
    ('edot0_per_s', 'Recovery reference strain rate', 's^-1', 1.e7, 1.e6, 1.e8, True),
    ('tau1_MPa', 'Thermal friction amplitude', 'MPa', 0., 0., 40., False),
    ('tau_decay_K', 'Friction decay temperature', 'K', 1., .1, 1000., True),
    ('debris0', 'Debris generation baseline', '1', 280., 0., 560., False),
    ('debris1', 'Debris thermal amplitude', '1', 0., 0., 100., False),
    ('debris_decay_K', 'Debris decay temperature', 'K', 100., 10., 500., True),
    ('grain_size_m', 'Grain size', 'm', 30.e-6, 10.e-6, 100.e-6, True),
    ('hp_coeff', 'Hall-Petch coefficient', '1', 0., 0., 1., False),
)
DD_PARAMETERS = tuple(r[0] for r in DD_COEFFICIENTS)
BOLTZ_MPa_m3_per_K = 1.380622e-29


def dd_defaults():
    return {r[0]: r[3] for r in DD_COEFFICIENTS}


def dd_descriptors():
    return [dict(name=n, label=label, unit=unit, display_scale=1., default=v,
                 lower=lo, upper=hi, strictly_positive=positive,
                 constitutive_model='dislocation_density')
            for n, label, unit, v, lo, hi, positive in DD_COEFFICIENTS]


def canonical_dd(values):
    if isinstance(values, dict):
        if set(values) != set(DD_PARAMETERS):
            raise ValueError('Exactly one value per native DD coefficient is required')
        p = {n: float(values[n]) for n in DD_PARAMETERS}
    else:
        if len(values) != len(DD_PARAMETERS):
            raise ValueError('Incorrect number of native DD coefficients')
        p = dict(zip(DD_PARAMETERS, map(float, values)))
    for n, _, _, _, _, _, positive in DD_COEFFICIENTS:
        if not np.isfinite(p[n]) or p[n] < 0 or (positive and p[n] <= 0):
            raise ValueError(f'{n} must be finite and {"positive" if positive else "nonnegative"}')
    # Native IOPTION=2 evaluates sqrt(rho_deb)*log(b*sqrt(rho_deb))
    # unconditionally; zero debris is not a supported native limit.
    if p['burgers_m']*np.sqrt(p['rho_debris_initial_per_m2']) >= 1.:
        raise ValueError('Native DD debris law requires b*sqrt(rho_debris)<1')
    return p


def dd_recovery(values, temperature_K, equivalent_rate_per_s):
    p = canonical_dd(values)
    if not np.isfinite(temperature_K) or temperature_K <= 0 or not np.isfinite(equivalent_rate_per_s) or equivalent_rate_per_s <= 0:
        raise ValueError('Positive finite temperature and equivalent strain rate required')
    factor = (p['chi_forest']*p['burgers_m']/p['activation_g'] *
              (1.-BOLTZ_MPa_m3_per_K*temperature_K/p['burgers_m']**3/p['drag_MPa'] *
               np.log(equivalent_rate_per_s/p['edot0_per_s'])))
    if not np.isfinite(factor) or factor < 0:
        raise ValueError('Native DD recovery factor must be nonnegative at this rate and temperature')
    return p['k1_per_m']*factor


def dd_strength(values, rho_systems, rho_debris, shear_modulus_MPa, temperature_K=298.):
    p = canonical_dd(values)
    rho = np.asarray(rho_systems, float)
    if not np.all(np.isfinite(rho)) or np.any(rho < 0) or not np.isfinite(rho_debris) or rho_debris <= 0:
        raise ValueError('Nonnegative forest and positive debris density required')
    if not np.isfinite(shear_modulus_MPa) or shear_modulus_MPa <= 0 or temperature_K <= 0:
        raise ValueError('Positive shear modulus and temperature required')
    b = p['burgers_m']; mu = shear_modulus_MPa
    return (p['tau0_MPa']+p['tau1_MPa']*np.exp(-temperature_K/p['tau_decay_K']) +
            p['chi_forest']*b*mu*np.sqrt(rho.sum()) -
            p['chi_debris']*b*mu*np.sqrt(rho_debris)*np.log(b*np.sqrt(rho_debris)) +
            p['hp_coeff']*mu*np.sqrt(b/p['grain_size_m']))


def dd_step(values, rho_systems, rho_debris, shear_increments, temperature_K, equivalent_rate_per_s, reference_temperature_K=298.):
    p = canonical_dd(values); rho = np.asarray(rho_systems, float)
    increments = np.asarray(shear_increments, float)
    if (rho.shape != increments.shape or not np.all(np.isfinite(rho)) or np.any(rho < 0)
            or not np.all(np.isfinite(increments)) or not np.isfinite(rho_debris) or rho_debris <= 0):
        raise ValueError('Finite matching shear increments, nonnegative forest and positive debris required')
    k2 = dd_recovery(p, temperature_K, equivalent_rate_per_s)
    updated = rho+(p['k1_per_m']*np.sqrt(rho)-k2*rho)*np.abs(increments)
    f = p['debris0']+p['debris1']*np.exp((reference_temperature_K-temperature_K)/p['debris_decay_K'])
    debris = rho_debris+f*k2*p['burgers_m']*np.sqrt(rho_debris)*np.sum(rho*np.abs(increments))
    if not np.all(np.isfinite(updated)) or np.any(updated < 0) or not np.isfinite(debris) or debris <= 0:
        raise ValueError('Native explicit DD step produced a negative or nonfinite density; refine the increment')
    return updated, float(debris)


def render_dd_hardening(values, temperature_K=298., equivalent_rate_per_s=.001):
    p = canonical_dd(values)
    dd_recovery(p, temperature_K, equivalent_rate_per_s)
    return '\n'.join([
        '*Constitutive law: native UPDATE_CRSS_DD, physical MPa/m/s/K inputs',
        '20      ihardlaw (native dislocation density)',
        '0       iratesens (native DD calls SCALE_GAMD0S)',
        f'117000. {p["grain_size_m"]:.12g} ! legacy SH_MOD overwritten by MU_MODE; grain size m',
        f'{p["chi_forest"]:.12g} {p["chi_debris"]:.12g} ! CHIfor CHIsub',
        f'{p["rho_debris_initial_per_m2"]:.12g} {temperature_K:.12g} {equivalent_rate_per_s:.12g} ! RHO_initW TEMPref EDOTref',
        '{110}<111> SLIP: physical native DD coefficients',
        f'{p["burgers_m"]:.12g} {p["activation_g"]:.12g} ! BURG m, normalized ACTENER',
        f'{p["k1_per_m"]:.12g} {p["drag_MPa"]:.12g} ! K1gener m^-1, DRAG MPa',
        f'{p["edot0_per_s"]:.12g} ! EDOT0 s^-1',
        f'{p["rho_initial_per_m2"]:.12g} ! RHO_INITS per system m^-2',
        f'{p["tau0_MPa"]:.12g} {p["tau1_MPa"]:.12g} {p["tau_decay_K"]:.12g} ! Atau0 Atau1 MPa, Atau2 K',
        f'{p["debris0"]:.12g} {p["debris1"]:.12g} {p["debris_decay_K"]:.12g} ! Fdeb0 Fdeb1 dimensionless, Fdeb2 K',
        f'{p["hp_coeff"]:.12g} ! HPcoef dimensionless',
    ])
