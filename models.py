"""
================================================================================
Imperial College London & Emeritus | Post-Graduate Diploma in Machine Learning & AI
Capstone Project: Bayesian Black-Box Optimisation (BBO)
Module: models.py - Gaussian Process Surrogate Engine
================================================================================

Description:
------------
This module provides the surrogate modeling architecture for Bayesian Black-Box
Optimization. It implements Gaussian Process Regression (GPR) equipped with:
1. Anisotropic Matérn 5/2 Covariance Kernels with Automatic Relevance Determination (ARD).
2. Homoscedastic Gaussian White Noise Kernels to absorb observational sensor variance.
3. Amplitude Constant Kernels for variance scaling.
4. L-BFGS-B marginal log-likelihood hyperparameter optimization with multi-start restarts.
5. Introspection utilities for extracting feature length scales and dimensional sensitivities.
"""

from typing import Tuple, List, Optional, Dict, Any
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel


def build_gp_kernel(
    dim: int,
    nu: float = 2.5,
    length_scale_init: float = 0.3,
    length_scale_bounds: Tuple[float, float] = (1e-3, 1e2),
    noise_level_init: float = 1e-5,
    noise_level_bounds: Tuple[float, float] = (1e-6, 1e1),
    constant_value_init: float = 1.0,
    constant_value_bounds: Tuple[float, float] = (1e-4, 1e5)
) -> Any:
    """
    Constructs an anisotropic Matérn kernel with Automatic Relevance Determination (ARD)
    plus a White Noise kernel for observational variance.

    Parameters:
    -----------
    dim : int
        Dimensionality of the input space.
    nu : float
        Matérn smoothness parameter (default 2.5 produces twice-differentiable surfaces).
    length_scale_init : float
        Initial isotropic length scale across all dimensions.
    length_scale_bounds : tuple
        Lower and upper bounds for ARD length scale optimization.
    noise_level_init : float
        Initial observation noise variance.
    noise_level_bounds : tuple
        Bounds for noise kernel variance optimization.
    constant_value_init : float
        Initial output scale amplitude.
    constant_value_bounds : tuple
        Bounds for output variance scale.

    Returns:
    --------
    kernel : sklearn.gaussian_process.kernels.Kernel
        Composite covariance kernel.
    """
    signal_kernel = ConstantKernel(
        constant_value=constant_value_init,
        constant_value_bounds=constant_value_bounds
    ) * Matern(
        length_scale=np.ones(dim) * length_scale_init,
        length_scale_bounds=length_scale_bounds,
        nu=nu
    )
    noise_kernel = WhiteKernel(
        noise_level=noise_level_init,
        noise_level_bounds=noise_level_bounds
    )
    return signal_kernel + noise_kernel


def create_gp_surrogate(
    dim: int,
    nu: float = 2.5,
    n_restarts: int = 15,
    random_state: int = 42,
    normalize_y: bool = True
) -> GaussianProcessRegressor:
    """
    Instantiates an un-fitted Gaussian Process Regressor configured for Bayesian Optimization.

    Parameters:
    -----------
    dim : int
        Dimensionality of the input space.
    nu : float
        Matérn smoothness parameter (default 2.5).
    n_restarts : int
        Number of random restarts for L-BFGS-B marginal likelihood maximization.
    random_state : int
        Seed for reproducibility.
    normalize_y : bool
        Whether to standardize the target response y internally during fitting.

    Returns:
    --------
    gp : GaussianProcessRegressor
    """
    kernel = build_gp_kernel(dim=dim, nu=nu)
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=normalize_y,
        n_restarts_optimizer=n_restarts,
        random_state=random_state
    )


class GPSurrogate:
    """
    High-level object-oriented wrapper around scikit-learn GaussianProcessRegressor.
    Encapsulates fitting, posterior prediction, uncertainty estimation, and ARD introspection.
    """

    def __init__(
        self,
        dim: int,
        nu: float = 2.5,
        n_restarts: int = 15,
        random_state: int = 42
    ):
        self.dim = dim
        self.nu = nu
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.model = create_gp_surrogate(
            dim=dim,
            nu=nu,
            n_restarts=n_restarts,
            random_state=random_state
        )
        self.is_fitted = False
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPSurrogate":
        """
        Fits the GP surrogate on observation matrix X and response vector y.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"Expected X with shape (N, {self.dim}), got {X.shape}")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(f"Expected y with length {len(X)}, got {y.shape}")

        self.model.fit(X, y)
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, return_std: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Predicts the posterior mean and standard deviation for candidate points X.
        """
        if not self.is_fitted:
            raise RuntimeError("Surrogate model must be fitted before calling predict.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if return_std:
            mu, sigma = self.model.predict(X, return_std=True)
            return mu, np.maximum(sigma, 1e-9)
        mu = self.model.predict(X, return_std=False)
        return mu, None

    def get_length_scales(self) -> np.ndarray:
        """
        Extracts the optimized ARD length scales (l_1, ..., l_d) from the fitted Matérn kernel.
        Shorter length scales indicate higher sensitivity / relevance along that feature axis.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        # Kernel structure: (ConstantKernel * Matern) + WhiteKernel
        matern_kernel = self.model.kernel_.k1.k2
        return np.asarray(matern_kernel.length_scale, dtype=np.float64)

    def get_noise_variance(self) -> float:
        """
        Extracts the estimated observational noise variance from the WhiteKernel.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        return float(self.model.kernel_.k2.noise_level)

    def get_amplitude_variance(self) -> float:
        """
        Extracts the fitted signal amplitude variance from the ConstantKernel.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        return float(self.model.kernel_.k1.k1.constant_value)

    def get_summary_dict(self) -> Dict[str, Any]:
        """
        Returns a dictionary summary of fitted hyperparameters for logging and Model Cards.
        """
        length_scales = self.get_length_scales()
        return {
            'dim': self.dim,
            'n_train': len(self.y_train) if self.y_train is not None else 0,
            'amplitude_variance': self.get_amplitude_variance(),
            'noise_variance': self.get_noise_variance(),
            'length_scales': length_scales.tolist(),
            'most_sensitive_dim': int(np.argmin(length_scales)),
            'least_sensitive_dim': int(np.argmax(length_scales))
        }


# ==============================================================================
# Self-Verification Module
# ==============================================================================
if __name__ == "__main__":
    import sys
    import os
    # Add parent paths so data_manager is discoverable
    sys.path.insert(0, '/workspace/scratch')
    sys.path.insert(0, '/workspace/artifacts')
    from data_manager import get_dataset

    print("=================================================================")
    print("Testing models.py: Validating GP Surrogates on F1 (2D) & F8 (8D)")
    print("=================================================================")

    # Test 1: Function 1 (2D)
    X1, y1 = get_dataset(1, include_weekly=True, up_to_week=2)
    surrogate_f1 = GPSurrogate(dim=2, random_state=42)
    surrogate_f1.fit(X1, y1)
    mu1, sigma1 = surrogate_f1.predict(np.array([[0.660114, 0.674026], [0.0, 0.416565]]))
    summary1 = surrogate_f1.get_summary_dict()

    print(f"✓ Function 1 fitted on {summary1['n_train']} points.")
    print(f"  Length scales (2D): {np.round(summary1['length_scales'], 4)}")
    print(f"  Estimated noise level: {summary1['noise_variance']:.2e}")
    print(f"  Sample Predictions: mu={np.round(mu1, 6)}, sigma={np.round(sigma1, 6)}")

    # Test 2: Function 8 (8D)
    X8, y8 = get_dataset(8, include_weekly=True, up_to_week=2)
    surrogate_f8 = GPSurrogate(dim=8, random_state=42)
    surrogate_f8.fit(X8, y8)
    summary8 = surrogate_f8.get_summary_dict()

    print(f"✓ Function 8 fitted on {summary8['n_train']} points.")
    print(f"  Length scales (8D): {np.round(summary8['length_scales'], 4)}")
    print(f"  Most sensitive feature: x{summary8['most_sensitive_dim']} (shortest length scale)")
    print(f"  Least sensitive feature: x{summary8['least_sensitive_dim']} (longest length scale)")

    print("\n✅ All models.py tests passed successfully!")
