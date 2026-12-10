"""Acquisition functions. All are maximised."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def ucb(mu, sd, beta: float = 1.0):
    return mu + beta * sd


def ei(mu, sd, best: float, xi: float = 0.0):
    """Expected improvement over `best`. `xi` is in y units (scale it by the y spread)."""
    imp = mu - best - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def max_sd(mu, sd):
    """Pure exploration: go where the model is least certain."""
    return sd
