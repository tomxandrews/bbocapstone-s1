"""
================================================================================
Imperial College London & Emeritus | Post-Graduate Diploma in Machine Learning & AI
Capstone Project: Bayesian Black-Box Optimisation (BBO)
Module 14 / Week 3 (Stage 2: Components 14.1 & 14.2)
================================================================================

File: acquisition.py
Description:
------------
This module implements the acquisition function policies governing the
exploration-exploitation trade-off in Bayesian Black-Box Optimization.

Acquisition functions evaluate the posterior distribution (mean mu and
uncertainty sigma) from Gaussian Process surrogate models to score the utility
of candidate query points across the search space.

Included Acquisition Functions:
--------------------------------
1. Upper Confidence Bound (UCB):
   alpha_UCB(x) = mu(x) + beta * sigma(x)
   - Balances predictive mean (exploitation) with epistemic uncertainty (exploration).
   - Features configurable exploration decay schedules across weekly iterations.

2. Expected Improvement (EI):
   alpha_EI(x) = (mu(x) - y^+ - xi) * Phi(Z) + sigma(x) * phi(Z)
   where Z = (mu(x) - y^+ - xi) / sigma(x)
   - Highly effective for unimodal summits and local peak exploitation.
   - Drove the ~3x yield surge in Function 5 (Chemical Yield) during Week 2.

3. Probability of Improvement (PI):
   alpha_PI(x) = Phi(Z)
   where Z = (mu(x) - y^+ - xi) / sigma(x)
   - Quantifies the probability that a candidate point exceeds the incumbent best.

4. Domain Strategy Factory:
   get_recommended_acquisition(function_id, week_number, y_best)
   - Maps each of the 8 capstone functions to its optimal acquisition policy.
================================================================================
"""

from typing import Callable, Dict, Any, Optional, Tuple, Union
import numpy as np
from scipy.stats import norm


# =====================================================================
# 1. Core Mathematical Acquisition Formulas
# =====================================================================

def upper_confidence_bound(
    mu: Union[float, np.ndarray],
    sigma: Union[float, np.ndarray],
    beta: float = 1.0
) -> Union[float, np.ndarray]:
    """
    Computes the Upper Confidence Bound (UCB) acquisition score.

    Formula:
        alpha_UCB(x) = mu(x) + beta * sigma(x)

    Parameters:
    -----------
    mu : float or np.ndarray
        Predicted posterior mean from the Gaussian Process surrogate.
    sigma : float or np.ndarray
        Predicted posterior standard deviation (uncertainty) from the surrogate.
    beta : float, default=1.0
        Exploration parameter controlling the trade-off. Higher beta encourages
        sampling in high-variance, unobserved regions; lower beta prioritizes
        local exploitation of predicted summits.

    Returns:
    --------
    score : float or np.ndarray
        UCB acquisition utility score.
    """
    mu_arr = np.asarray(mu)
    sigma_arr = np.asarray(sigma)
    sigma_arr = np.maximum(sigma_arr, 1e-12)
    return mu_arr + beta * sigma_arr


def expected_improvement(
    mu: Union[float, np.ndarray],
    sigma: Union[float, np.ndarray],
    y_best: float,
    xi: float = 0.01
) -> Union[float, np.ndarray]:
    """
    Computes analytic Expected Improvement (EI) over the current incumbent best.

    Formula:
        alpha_EI(x) = (mu(x) - y^+ - xi) * Phi(Z) + sigma(x) * phi(Z)
        where Z = (mu(x) - y^+ - xi) / sigma(x)
        Phi(Z) is the standard normal cumulative distribution function (CDF).
        phi(Z) is the standard normal probability density function (PDF).

    Parameters:
    -----------
    mu : float or np.ndarray
        Predicted posterior mean from the Gaussian Process surrogate.
    sigma : float or np.ndarray
        Predicted posterior standard deviation from the surrogate.
    y_best : float
        The maximum target response value observed so far (incumbent best).
    xi : float, default=0.01
        Exploration bonus parameter controlling the minimum desired improvement.

    Returns:
    --------
    ei : float or np.ndarray
        Expected Improvement utility score (non-negative).
    """
    mu_arr = np.asarray(mu, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)

    is_scalar = (mu_arr.ndim == 0)
    mu_arr = np.atleast_1d(mu_arr)
    sigma_arr = np.atleast_1d(sigma_arr)

    # Avoid zero division and numerical instability
    mask_positive_sigma = sigma_arr > 1e-9
    improvement = mu_arr - y_best - xi

    ei = np.zeros_like(mu_arr)

    if np.any(mask_positive_sigma):
        imp_sub = improvement[mask_positive_sigma]
        sig_sub = sigma_arr[mask_positive_sigma]
        z = imp_sub / sig_sub

        ei[mask_positive_sigma] = imp_sub * norm.cdf(z) + sig_sub * norm.pdf(z)

    # For points with near-zero sigma, improvement is purely deterministic
    mask_zero_sigma = ~mask_positive_sigma
    if np.any(mask_zero_sigma):
        ei[mask_zero_sigma] = np.maximum(0.0, improvement[mask_zero_sigma])

    # Ensure numerical non-negativity
    ei = np.maximum(0.0, ei)

    return float(ei[0]) if is_scalar else ei


def probability_of_improvement(
    mu: Union[float, np.ndarray],
    sigma: Union[float, np.ndarray],
    y_best: float,
    xi: float = 0.01
) -> Union[float, np.ndarray]:
    """
    Computes analytic Probability of Improvement (PI) over the incumbent best.

    Formula:
        alpha_PI(x) = Phi((mu(x) - y^+ - xi) / sigma(x))

    Parameters:
    -----------
    mu : float or np.ndarray
        Predicted posterior mean from the Gaussian Process surrogate.
    sigma : float or np.ndarray
        Predicted posterior standard deviation from the surrogate.
    y_best : float
        The maximum target response value observed so far.
    xi : float, default=0.01
        Exploration margin parameter.

    Returns:
    --------
    pi : float or np.ndarray
        Probability of Improvement score in [0.0, 1.0].
    """
    mu_arr = np.asarray(mu, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)

    is_scalar = (mu_arr.ndim == 0)
    mu_arr = np.atleast_1d(mu_arr)
    sigma_arr = np.atleast_1d(sigma_arr)

    mask_positive_sigma = sigma_arr > 1e-9
    pi = np.zeros_like(mu_arr)

    if np.any(mask_positive_sigma):
        z = (mu_arr[mask_positive_sigma] - y_best - xi) / sigma_arr[mask_positive_sigma]
        pi[mask_positive_sigma] = norm.cdf(z)

    # For zero variance, step function: 1.0 if mu > y_best + xi else 0.0
    mask_zero_sigma = ~mask_positive_sigma
    if np.any(mask_zero_sigma):
        pi[mask_zero_sigma] = np.where(mu_arr[mask_zero_sigma] > (y_best + xi), 1.0, 0.0)

    return float(pi[0]) if is_scalar else pi


# =====================================================================
# 2. Dynamic Exploration-Exploitation Scheduling
# =====================================================================

def decay_beta(
    initial_beta: float,
    iteration: int,
    decay_rate: float = 0.85,
    min_beta: float = 0.4
) -> float:
    """
    Applies an exponential decay schedule to the UCB exploration parameter beta.

    Parameters:
    -----------
    initial_beta : float
        Starting exploration weight (e.g., 2.5 in Week 1).
    iteration : int
        Current iteration cycle number (1 for Week 1, 2 for Week 2, etc.).
    decay_rate : float, default=0.85
        Multiplicative decay factor per iteration round.
    min_beta : float, default=0.4
        Lower bound floor to maintain baseline non-zero exploration.

    Returns:
    --------
    beta_t : float
        Decayed exploration parameter for the current iteration.
    """
    if iteration <= 1:
        return float(initial_beta)
    beta_t = initial_beta * (decay_rate ** (iteration - 1))
    return float(max(min_beta, beta_t))


# =====================================================================
# 3. Object-Oriented Acquisition Classes
# =====================================================================

class BaseAcquisition:
    """Abstract base class for acquisition functions."""

    def __init__(self, name: str):
        self.name = name

    def __call__(
        self,
        mu: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        raise NotImplementedError("Subclasses must implement __call__.")

    def get_params(self) -> Dict[str, Any]:
        return {'name': self.name}


class UpperConfidenceBound(BaseAcquisition):
    """
    Callable object representing Upper Confidence Bound (UCB).
    """

    def __init__(self, beta: float = 1.0):
        super().__init__(name='UCB')
        self.beta = float(beta)

    def __call__(
        self,
        mu: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        return upper_confidence_bound(mu, sigma, beta=self.beta)

    def get_params(self) -> Dict[str, Any]:
        return {'name': self.name, 'beta': self.beta}

    def __repr__(self) -> str:
        return f"UpperConfidenceBound(beta={self.beta:.4f})"


class ExpectedImprovement(BaseAcquisition):
    """
    Callable object representing Expected Improvement (EI).
    """

    def __init__(self, y_best: float, xi: float = 0.01):
        super().__init__(name='EI')
        self.y_best = float(y_best)
        self.xi = float(xi)

    def __call__(
        self,
        mu: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        return expected_improvement(mu, sigma, y_best=self.y_best, xi=self.xi)

    def get_params(self) -> Dict[str, Any]:
        return {'name': self.name, 'y_best': self.y_best, 'xi': self.xi}

    def __repr__(self) -> str:
        return f"ExpectedImprovement(y_best={self.y_best:.4f}, xi={self.xi:.4f})"


class ProbabilityOfImprovement(BaseAcquisition):
    """
    Callable object representing Probability of Improvement (PI).
    """

    def __init__(self, y_best: float, xi: float = 0.01):
        super().__init__(name='PI')
        self.y_best = float(y_best)
        self.xi = float(xi)

    def __call__(
        self,
        mu: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        return probability_of_improvement(mu, sigma, y_best=self.y_best, xi=self.xi)

    def get_params(self) -> Dict[str, Any]:
        return {'name': self.name, 'y_best': self.y_best, 'xi': self.xi}

    def __repr__(self) -> str:
        return f"ProbabilityOfImprovement(y_best={self.y_best:.4f}, xi={self.xi:.4f})"


# =====================================================================
# 4. Domain-Informed Strategy Policy Manager
# =====================================================================

def get_recommended_acquisition(
    function_id: int,
    week_number: int,
    y_best: float
) -> BaseAcquisition:
    """
    Returns the scientifically recommended acquisition function policy for a given
    capstone function and iteration cycle, encoding our domain physics strategy.

    Strategic Rationale per Function:
    ---------------------------------
    - Function 1 (Radiation Source Detection, 2D):
      Maintains moderate UCB (beta=1.5 in W1 -> beta=1.0 in W2/W3) to avoid getting
      trapped on the uninformative 0.0 flat plateau, then exploits centroid near active detections.
    - Function 2 (Noisy Likelihood, 2D):
      Uses calibrated low-beta UCB (0.8) to balance severe observational noise with
      interior ridge ascent.
    - Function 3 (Drug Side-Effects, 3D):
      Uses calibrated UCB (beta=0.8) to advance active compounds while staying within
      safe side-effect bounds (x2 <= 0.15).
    - Function 4 (Warehouse Placement, 4D):
      Decayed UCB (beta=1.5 -> 0.8) transitioning toward local exploitation after
      establishing a new global maximum (-3.857021 in Week 2).
    - Function 5 (Chemical Yield, 4D):
      Expected Improvement (EI) with xi=0.01. Strong unimodal concavity makes EI
      ideal for exploiting the ascending yield ridge (which nearly tripled yield in Week 2).
    - Function 6 (Cake Recipe Penalties, 5D):
      Low-beta UCB (beta=0.8) combined with domain constraints (x4 <= 0.025) to avoid
      taster penalty drops.
    - Function 7 (6D Neural Hyperparameters):
      Decayed UCB (beta=1.2 -> 0.8) navigating multi-cluster hyper-volume.
    - Function 8 (8D Deep Architecture Tuning):
      Low-beta UCB (beta=0.8) to exploit the 4D hyper-corner (x0..x3 <= 0.05).

    Parameters:
    -----------
    function_id : int
        Function identifier (1 through 8).
    week_number : int
        Iteration cycle (1 for Week 1, 2 for Week 2, 3 for Week 3).
    y_best : float
        Current maximum observed output for the function.

    Returns:
    --------
    acquisition : BaseAcquisition
        Configured acquisition object ready for optimization.
    """
    if function_id == 5:
        # Function 5 is unimodal and benefits decisively from Expected Improvement
        return ExpectedImprovement(y_best=y_best, xi=0.01)

    # Beta schedule by function and week
    beta_schedules: Dict[int, Dict[int, float]] = {
        1: {1: 2.0, 2: 1.5, 3: 1.0},
        2: {1: 1.5, 2: 1.2, 3: 0.8},
        3: {1: 1.5, 2: 1.0, 3: 0.8},
        4: {1: 2.0, 2: 1.5, 3: 0.8},
        6: {1: 1.5, 2: 1.0, 3: 0.8},
        7: {1: 1.5, 2: 1.2, 3: 0.8},
        8: {1: 1.5, 2: 1.0, 3: 0.8},
    }

    schedule = beta_schedules.get(function_id, {1: 1.5, 2: 1.0, 3: 0.8})
    beta = schedule.get(week_number, decay_beta(1.5, week_number))

    return UpperConfidenceBound(beta=beta)


# =====================================================================
# 5. Standalone Module Verification & Demonstration
# =====================================================================

if __name__ == '__main__':
    print("=" * 65)
    print("Testing acquisition.py: Validating Formulas & Strategy Policies")
    print("=" * 65)

    # Test numerical evaluation
    test_mu = np.array([10.0, 12.0, 15.0])
    test_sigma = np.array([2.0, 1.0, 0.5])
    test_y_best = 12.0

    # 1. UCB test
    ucb_scores = upper_confidence_bound(test_mu, test_sigma, beta=1.5)
    print(f"✓ UCB (beta=1.5): {ucb_scores.round(4)}")
    assert np.allclose(ucb_scores, [13.0, 13.5, 15.75]), "UCB calculation error"

    # 2. EI test
    ei_scores = expected_improvement(test_mu, test_sigma, y_best=test_y_best, xi=0.01)
    print(f"✓ EI (y_best=12.0): {ei_scores.round(4)}")
    assert ei_scores[2] > ei_scores[0], "EI monotonic ordering error"

    # 3. PI test
    pi_scores = probability_of_improvement(test_mu, test_sigma, y_best=test_y_best, xi=0.01)
    print(f"✓ PI (y_best=12.0): {pi_scores.round(4)}")
    assert 0.0 <= pi_scores.min() and pi_scores.max() <= 1.0, "PI probability range error"

    # 4. Beta decay test
    b1 = decay_beta(2.5, iteration=1)
    b2 = decay_beta(2.5, iteration=2)
    b3 = decay_beta(2.5, iteration=3)
    print(f"✓ Beta decay schedule: W1={b1:.3f} -> W2={b2:.3f} -> W3={b3:.3f}")
    assert b1 > b2 > b3, "Beta decay monotonicity error"

    # 5. Policy factory test
    print("\n--- Strategy Factory Policies (Week 3) ---")
    for fid in range(1, 9):
        acq = get_recommended_acquisition(fid, week_number=3, y_best=10.0)
        print(f"  Function {fid}: {acq}")

    print("\n✅ All acquisition.py tests passed successfully!")
