"""Gaussian process surrogate: ARD Matern 5/2 plus a fitted noise term."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def make_kernel(dim: int, nu: float = 2.5, max_noise: float | None = None):
    """ARD Matern + white noise. `max_noise` caps the noise sd as a fraction of the output sd
    (e.g. 0.01 = at most 1%); None lets the noise be fitted freely up to the full output sd."""
    hi = 1.0 if max_noise is None else float(max_noise) ** 2      # variance, standardised units
    lo = min(1e-8, hi / 10)
    return (ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.full(dim, 0.3), length_scale_bounds=(1e-2, 1e2), nu=nu)
            + WhiteKernel(min(1e-3, hi / 2), (lo, hi)))


class Surrogate:
    """Fits on standardised y; predictions come back in the original units."""

    def __init__(self, dim: int, nu: float = 2.5, n_restarts: int = 10, seed: int = 0,
                 max_noise: float | None = None):
        self.dim = dim
        self.gp = GaussianProcessRegressor(make_kernel(dim, nu, max_noise), normalize_y=True,
                                           n_restarts_optimizer=n_restarts, random_state=seed)

    def fit(self, X, y) -> "Surrogate":
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(self.X, self.y)
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        mu, sd = self.gp.predict(X, return_std=True)
        return mu, np.maximum(sd, 1e-12)

    # ---- introspection used in the notebook and docs -------------------------
    @property
    def length_scales(self) -> np.ndarray:
        return np.atleast_1d(self.gp.kernel_.k1.k2.length_scale)

    @property
    def noise_sd(self) -> float:
        """Estimated observation noise standard deviation, in original y units."""
        # normalize_y=True scales y by its (population) sd before fitting; undo that here
        # without relying on sklearn's private _y_train_std.
        y_sd = float(np.std(self.y)) or 1.0
        return float(np.sqrt(self.gp.kernel_.k2.noise_level) * y_sd)

    def best_by_mean(self):
        """Observed point with the highest posterior mean: the noise-aware incumbent."""
        mu, _ = self.predict(self.X)
        i = int(np.argmax(mu))
        return self.X[i], float(mu[i])

    def loo_errors(self) -> np.ndarray:
        """Leave-one-out prediction errors with hyperparameters held at the full-data fit."""
        errs = np.empty(len(self.y))
        for i in range(len(self.y)):
            m = np.ones(len(self.y), bool)
            m[i] = False
            gp = GaussianProcessRegressor(self.gp.kernel_, normalize_y=True, optimizer=None)
            gp.fit(self.X[m], self.y[m])
            errs[i] = self.y[i] - gp.predict(self.X[i:i + 1])[0]
        return errs
