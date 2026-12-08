"""
================================================================================
Imperial College London & Emeritus | Post-Graduate Diploma in Machine Learning & AI
Capstone Project: Bayesian Black-Box Optimisation (BBO)
Module: optimizer.py - Optimization Engine & Search Strategies
================================================================================

Description:
------------
This module implements numerical optimization routines for finding the global maximum
of acquisition functions across continuous, bounded hypercubes [0.000000, 0.999999]^d.

Key Components:
---------------
1. Hybrid Quasi-Random Initialisation:
   - Scrambled Sobol sequence sampling (4,096 points) across continuous hypercubes.
   - Low-discrepancy coverage prevents optimizer trapping in sparse corners.
2. Multi-Start Local Search:
   - Evaluates acquisition scores across Sobol candidates.
   - Seeds multi-start L-BFGS-B gradient-based local optimizers at the top candidate points.
3. Trust-Region Support:
   - Allows bounding searches to local trust regions around high-performing peaks (e.g., F4, F5).
4. Portal Submission Formatting:
   - Clamps and formats continuous coordinate vectors into exact 6-decimal hyphenated
     strings (x1-x2-...-xd) with no spaces around dashes, strictly compliant with portal requirements.
"""

from typing import Callable, List, Optional, Tuple, Union
import numpy as np
from scipy.optimize import minimize
from scipy.stats.qmc import Sobol

import sys
import os

# Ensure local module imports work seamlessly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_manager import (
    format_coordinate_string,
    parse_coordinate_string,
    get_dataset,
    get_current_best,
    get_metadata,
)
from models import GPSurrogate, create_gp_surrogate
from acquisition import (
    UpperConfidenceBound,
    ExpectedImprovement,
    get_recommended_acquisition,
)


def generate_sobol_candidates(
    dim: int,
    n_samples: int = 4096,
    bounds: Optional[List[Tuple[float, float]]] = None,
    seed: int = 42
) -> np.ndarray:
    """
    Generates quasi-random candidate points across the bounded hypercube using scrambled Sobol sequences.

    Parameters:
    -----------
    dim : int
        Dimensionality of the search space.
    n_samples : int
        Number of quasi-random samples to generate (default 4096, ideally a power of 2).
    bounds : Optional[List[Tuple[float, float]]]
        Per-dimension (lower, upper) bounds. Defaults to [0.000000, 0.999999]^d.
    seed : int
        Random seed for scrambling reproducibility.

    Returns:
    --------
    candidates : np.ndarray of shape (n_samples, dim)
        Scaled candidate coordinates within the specified bounds.
    """
    if bounds is None:
        bounds = [(0.000000, 0.999999)] * dim

    # Scrambled Sobol sequence generator
    sampler = Sobol(d=dim, scramble=True, seed=seed)
    unit_samples = sampler.random(n_samples)

    # Scale from unit hypercube [0, 1)^d to specified bounds [low, high]
    lower_bounds = np.array([b[0] for b in bounds])
    upper_bounds = np.array([b[1] for b in bounds])
    candidates = lower_bounds + unit_samples * (upper_bounds - lower_bounds)

    return np.clip(candidates, lower_bounds, upper_bounds)


def optimize_acquisition(
    surrogate: GPSurrogate,
    acquisition_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    dim: int,
    bounds: Optional[List[Tuple[float, float]]] = None,
    n_candidates: int = 4096,
    n_restarts: int = 15,
    random_state: int = 42
) -> Tuple[np.ndarray, float]:
    """
    Locates the candidate coordinate vector that maximizes the acquisition function
    using hybrid Sobol sampling followed by multi-start L-BFGS-B local refinement.

    Parameters:
    -----------
    surrogate : GPSurrogate
        Trained Gaussian Process surrogate model.
    acquisition_func : Callable
        Acquisition function mapping (mu, sigma) -> acquisition_score.
    dim : int
        Dimensionality of the feature space.
    bounds : Optional[List[Tuple[float, float]]]
        Search domain bounds. Defaults to [(0.0, 0.999999)] * dim.
    n_candidates : int
        Number of quasi-random Sobol sequence evaluations (default 4096).
    n_restarts : int
        Number of top candidate points used to initialize multi-start L-BFGS-B local search.
    random_state : int
        Reproducibility seed.

    Returns:
    --------
    best_x : np.ndarray of shape (dim,)
        Optimal coordinate vector in the continuous bounded domain.
    best_acq_value : float
        Maximum acquisition score achieved.
    """
    if bounds is None:
        bounds = [(0.000000, 0.999999)] * dim

    # Step 1: Broad quasi-random candidate generation
    candidates = generate_sobol_candidates(
        dim=dim,
        n_samples=n_candidates,
        bounds=bounds,
        seed=random_state
    )

    # Step 2: Vectorized surrogate evaluation across all candidate points
    mu_cand, sigma_cand = surrogate.predict(candidates)
    acq_scores = acquisition_func(mu_cand, sigma_cand)

    # Step 3: Identify the top candidates to seed multi-start gradient searches
    top_indices = np.argsort(acq_scores)[::-1][:n_restarts]
    initial_seeds = candidates[top_indices]

    best_x = initial_seeds[0]
    best_val = acq_scores[top_indices[0]]

    # Step 4: Multi-start local optimization using L-BFGS-B
    def negative_acquisition(x_vec: np.ndarray) -> float:
        x_2d = np.atleast_2d(x_vec)
        mu, sigma = surrogate.predict(x_2d)
        score = acquisition_func(mu, sigma)
        return -float(np.squeeze(score))

    for x0 in initial_seeds:
        res = minimize(
            fun=negative_acquisition,
            x0=x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 100, "ftol": 1e-7}
        )
        if res.success:
            score = -res.fun
            if score > best_val:
                best_val = score
                best_x = res.x

    # Ensure coordinates remain strictly within domain limits
    lower_bounds = np.array([b[0] for b in bounds])
    upper_bounds = np.array([b[1] for b in bounds])
    best_x = np.clip(best_x, lower_bounds, upper_bounds)

    return best_x, float(best_val)


class BayesianOptimizer:
    """
    End-to-end Bayesian Optimization loop controller for a single black-box function.
    Coordinates data ingestion, surrogate fitting, acquisition selection, and candidate search.
    """

    def __init__(
        self,
        function_id: int,
        random_state: int = 42
    ):
        self.function_id = function_id
        self.random_state = random_state
        self.meta = get_metadata(function_id)
        self.dim = self.meta["dim"]
        self.domain = self.meta["domain"]
        self.surrogate = GPSurrogate(dim=self.dim, random_state=random_state)
        self.bounds = [(0.000000, 0.999999)] * self.dim

    def fit(self, up_to_week: int = 2) -> "BayesianOptimizer":
        """
        Loads cumulative data up to the specified week and fits the GP surrogate.
        """
        X, y = get_dataset(self.function_id, include_weekly=True, up_to_week=up_to_week)
        self.surrogate.fit(X, y)
        self.X = X
        self.y = y
        self.y_best = float(np.max(y))
        self.x_best = X[np.argmax(y)]
        return self

    def suggest_next_query(
        self,
        week: int = 3,
        acquisition_func: Optional[Callable] = None,
        custom_bounds: Optional[List[Tuple[float, float]]] = None,
        n_candidates: int = 4096,
        n_restarts: int = 15
    ) -> dict:
        """
        Computes the next recommended evaluation point for the portal.

        Parameters:
        -----------
        week : int
            Current optimization week number (used for strategy selection).
        acquisition_func : Optional[Callable]
            Override acquisition function. If None, uses strategy factory.
        custom_bounds : Optional[List[Tuple[float, float]]]
            Optional trust-region bounds.
        n_candidates : int
            Number of quasi-random Sobol samples.
        n_restarts : int
            Number of local search starts.

        Returns:
        --------
        result : dict
            Dictionary containing optimal coordinate vector, submission string,
            predicted mean, predicted uncertainty, and acquisition value.
        """
        if acquisition_func is None:
            acquisition_func = get_recommended_acquisition(
                function_id=self.function_id,
                week_number=week,
                y_best=self.y_best
            )

        search_bounds = custom_bounds if custom_bounds is not None else (get_trust_region_bounds(self.function_id, week) or self.bounds)

        best_x, best_acq = optimize_acquisition(
            surrogate=self.surrogate,
            acquisition_func=acquisition_func,
            dim=self.dim,
            bounds=search_bounds,
            n_candidates=n_candidates,
            n_restarts=n_restarts,
            random_state=self.random_state
        )

        mu, sigma = self.surrogate.predict(np.atleast_2d(best_x))
        sub_str = format_coordinate_string(best_x)

        return {
            "function_id": self.function_id,
            "domain": self.domain,
            "dim": self.dim,
            "x_vector": best_x,
            "suggested_x": best_x,
            "submission_string": sub_str,
            "predicted_mu": float(np.squeeze(mu)),
            "predicted_sigma": float(np.squeeze(sigma)),
            "acquisition_score": best_acq,
            "current_best_y": self.y_best,
            "current_best_x": self.x_best,
        }


def format_submission_vector(x_vector: np.ndarray) -> str:
    """
    Convenience wrapper to format an arbitrary vector into the portal-compliant 6-decimal string.
    """
    return format_coordinate_string(x_vector)


def validate_submission_string(sub_str: str, expected_dim: int) -> bool:
    """
    Verifies that a formatted coordinate string complies strictly with portal constraints:
    - Exactly expected_dim values separated by '-'
    - Each value has 6 decimal digits and starts with '0.'
    - Values are bounded between 0.000000 and 0.999999
    """
    try:
        parts = sub_str.split("-")
        if len(parts) != expected_dim:
            return False
        for p in parts:
            if not p.startswith("0."):
                return False
            if len(p.split(".")[1]) != 6:
                return False
            val = float(p)
            if val < 0.0 or val > 0.999999:
                return False
        return True
    except Exception:
        return False


if __name__ == "__main__":
    print("=================================================================")
    print("Testing optimizer.py: Validating Hybrid Sobol & Search Pipeline")
    print("=================================================================")

    # Test candidate generation
    cands = generate_sobol_candidates(dim=4, n_samples=1024, seed=42)
    print(f"✓ Sobol candidates generated: shape={cands.shape}, min={cands.min():.6f}, max={cands.max():.6f}")

    # Test BayesianOptimizer on Function 1 (2D)
    opt1 = BayesianOptimizer(function_id=1).fit(up_to_week=2)
    res1 = opt1.suggest_next_query(week=3)
    print(f"✓ Function 1 query: {res1['submission_string']} | Pred Mu: {res1['predicted_mu']:.6f} | Sigma: {res1['predicted_sigma']:.6f}")
    assert validate_submission_string(res1['submission_string'], 2), "Function 1 string validation failed"

    # Test BayesianOptimizer on Function 5 (4D Unimodal Chemical Yield)
    opt5 = BayesianOptimizer(function_id=5).fit(up_to_week=2)
    # Define trust region along upper boundary
    trust_bounds_f5 = [(0.15, 0.35), (0.75, 0.999999), (0.90, 0.999999), (0.90, 0.999999)]
    res5 = opt5.suggest_next_query(week=3, custom_bounds=trust_bounds_f5)
    print(f"✓ Function 5 query: {res5['submission_string']} | Pred Mu: {res5['predicted_mu']:.2f} | Sigma: {res5['predicted_sigma']:.2f}")
    assert validate_submission_string(res5['submission_string'], 4), "Function 5 string validation failed"

    # Test BayesianOptimizer on Function 8 (8D Hyperparameter Tuning)
    opt8 = BayesianOptimizer(function_id=8).fit(up_to_week=2)
    res8 = opt8.suggest_next_query(week=3, n_candidates=2048, n_restarts=5)
    print(f"✓ Function 8 query: {res8['submission_string']} | Pred Mu: {res8['predicted_mu']:.4f} | Sigma: {res8['predicted_sigma']:.4f}")
    assert validate_submission_string(res8['submission_string'], 8), "Function 8 string validation failed"

    print("\n✅ All optimizer.py tests passed successfully!")

def get_trust_region_bounds(function_id: int, week: int = 10):
    if week < 6:
        return None
    if function_id == 1:
        return [(0.635000, 0.655000), (0.740000, 0.755000)]
    elif function_id == 2:
        return [(0.685000, 0.705000), (0.005000, 0.025000)]
    elif function_id == 3:
        return [(0.985000, 0.999999), (0.520000, 0.600000), (0.850000, 0.890000)]
    elif function_id == 4:
        return [(0.400000, 0.430000), (0.410000, 0.435000), (0.370000, 0.400000), (0.435000, 0.460000)]
    elif function_id == 5:
        return [(0.999990, 0.999999), (0.000000, 0.015000), (0.999990, 0.999999), (0.999990, 0.999999)]
    elif function_id == 6:
        return [(0.500000, 0.535000), (0.350000, 0.390000), (0.610000, 0.660000), (0.640000, 0.690000), (0.015000, 0.024000)]
    elif function_id == 7:
        return [(0.000000, 0.000000), (0.160000, 0.210000), (0.550000, 0.610000), (0.190000, 0.250000), (0.330000, 0.380000), (0.690000, 0.750000)]
    elif function_id == 8:
        return [(0.070000, 0.110000), (0.100000, 0.140000), (0.060000, 0.100000), (0.120000, 0.160000), (0.999990, 0.999999), (0.540000, 0.590000), (0.230000, 0.280000), (0.140000, 0.180000)]
    return None
