"""Fixed affine parameter coordinates and constrained uniform priors."""
from dataclasses import dataclass, field
import numpy as np
from scipy.stats import qmc


@dataclass
class ParameterSpace:
    names: list[str]
    lower: np.ndarray
    upper: np.ndarray
    slope_pairs: list[tuple[int, int]] = field(default_factory=list)
    ordering_limits: list[dict] = field(default_factory=list)
    model_valid: object = field(default=None,repr=False)

    def __post_init__(self):
        self.lower = np.asarray(self.lower, float)
        self.upper = np.asarray(self.upper, float)
        if (self.lower.shape != self.upper.shape or len(self.names) != len(self.lower)
                or not np.all(np.isfinite([self.lower, self.upper]))
                or np.any(self.upper <= self.lower) or len(set(self.names)) != len(self.names)):
            raise ValueError("Finite ordered bounds and unique parameter names are required")
        for a, b in self.slope_pairs:
            if not (0 <= a < self.d and 0 <= b < self.d) or self.upper[a] < self.lower[b]:
                raise ValueError("Invalid or infeasible slope ordering")
        for limit in self.ordering_limits:
            j=limit['index']
            if not 0<=j<self.d or limit.get('minimum',-np.inf)>self.upper[j] or limit.get('maximum',np.inf)<self.lower[j]:
                raise ValueError('Infeasible free/fixed Voce slope ordering')

    @property
    def d(self):
        return len(self.names)

    def physical(self, z):
        return self.lower + np.asarray(z)*(self.upper-self.lower)

    def unit(self, theta):
        return (np.asarray(theta)-self.lower)/(self.upper-self.lower)

    def valid(self, z):
        z = np.asarray(z, float)
        if z.shape != (self.d,) or not np.all(np.isfinite(z)) or np.any((z < 0) | (z > 1)):
            return False
        theta = self.physical(z)
        return all(theta[a] >= theta[b] for a, b in self.slope_pairs) and all(
            limit.get('minimum',-np.inf)<=theta[limit['index']]<=limit.get('maximum',np.inf) for limit in self.ordering_limits) and (self.model_valid is None or self.model_valid(theta))

    def logprior(self, z):
        # A uniform physical prior has a constant affine Jacobian in unit coordinates.
        return 0. if self.valid(z) else -np.inf

    def design(self, n, seed=0):
        if n <= 0:
            raise ValueError("Positive design size required")
        sampler = qmc.LatinHypercube(self.d, seed=seed)
        accepted = []
        for _ in range(1000):
            accepted.extend(z for z in sampler.random(max(n-len(accepted), 1)) if self.valid(z))
            if len(accepted) >= n:
                return np.asarray(accepted[:n])
        raise ValueError("Prior domain too small or infeasible for rejection sampling")


def finite_difference(function, z, step=1e-4, valid=None):
    """Jacobian in unit coordinates, one-sided at box boundaries."""
    z = np.asarray(z, float)
    columns = []
    for j in range(len(z)):
        lo, hi = z.copy(), z.copy()
        lo[j] = max(0., z[j]-step); hi[j] = min(1., z[j]+step)
        if valid is not None:
            if not valid(lo): lo = z.copy()
            if not valid(hi): hi = z.copy()
        if hi[j]<=lo[j]:
            raise ValueError('No admissible coordinate perturbation for sensitivity audit')
        columns.append((np.asarray(function(hi))-np.asarray(function(lo)))/(hi[j]-lo[j]))
    return np.stack(columns, axis=-1)
