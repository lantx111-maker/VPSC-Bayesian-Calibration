"""Separable complete-response GP with an explicit numerical nugget."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


class BlockGP:
    def __init__(self, length_scale=None, nugget=1e-8, independent_outputs=False):
        if nugget <= 0:
            raise ValueError("Numerical nugget must be positive")
        self.length_scale = length_scale
        self.nugget = nugget
        self.independent_outputs = independent_outputs

    def kernel(self, x, y, length_scale=None):
        ell = np.asarray(self.length_scale if length_scale is None else length_scale)
        r = np.sqrt(np.sum(((np.atleast_2d(x)[:,None,:]-np.atleast_2d(y)[None,:,:])/ell)**2, axis=-1))
        a = np.sqrt(5)*r
        return (1+a+5*r*r/3)*np.exp(-a)

    def fit(self, x, y, output_cov=None, optimise=True):
        self.x = np.atleast_2d(np.asarray(x, float)).copy()
        y = np.atleast_2d(np.asarray(y, float))
        if len(self.x) != len(y) or not len(y) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(self.x)):
            raise ValueError("Finite matching training arrays required")
        n, m = y.shape
        self.mean = y.mean(axis=0)
        centered = y-self.mean
        if output_cov is None:
            raw = centered.T@centered/max(n-1, 1)
            scale = np.maximum(np.diag(raw), np.maximum(np.abs(self.mean), 1.)**2*1e-10)
            self.B = .9*raw + .1*np.diag(scale)
        else:
            self.B = np.asarray(output_cov, float).copy()
        if self.B.shape != (m, m):
            raise ValueError("Output covariance shape mismatch")
        if self.independent_outputs:
            self.B = np.diag(np.diag(self.B))
        bf = cho_factor(self.B, lower=True)
        self.length_scale = np.broadcast_to(.35 if self.length_scale is None else self.length_scale, (self.x.shape[1],)).copy()
        if np.any(self.length_scale <= 0):
            raise ValueError("Positive GP length scales required")
        gram_y = centered@cho_solve(bf, centered.T)

        def objective(logell):
            k = self.kernel(self.x, self.x, np.exp(logell))+self.nugget*np.eye(n)
            try:
                f = cho_factor(k, lower=True)
                return .5*(m*2*np.log(np.diag(f[0])).sum()+np.trace(cho_solve(f, gram_y)))
            except np.linalg.LinAlgError:
                return 1e100

        if optimise and n >= 4:
            fit = minimize(objective, np.log(self.length_scale), method='L-BFGS-B',
                           bounds=[(np.log(.03), np.log(3.))]*len(self.length_scale), options={'maxiter': 45})
            if np.isfinite(fit.fun):
                self.length_scale = np.exp(fit.x)
        self.factor = cho_factor(self.kernel(self.x, self.x)+self.nugget*np.eye(n), lower=True)
        self.alpha = cho_solve(self.factor, centered)
        return self

    def predict(self, x):
        return self.mean+self.kernel(x, self.x)@self.alpha

    def scalar_covariance(self, x, y):
        c = self.kernel(x, y)-self.kernel(x, self.x)@cho_solve(self.factor, self.kernel(self.x, y))
        return c

    def covariance(self, x, y):
        return self.scalar_covariance(x, y)[:,:,None,None]*self.B

    def query_variance(self, x):
        return (max(float(self.scalar_covariance([x], [x])[0,0]), 0.)+self.nugget)*self.B
