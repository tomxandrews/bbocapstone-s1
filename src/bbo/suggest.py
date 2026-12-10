"""Choose the next query for one function from its config entry.

Search: scrambled Sobol candidates inside the allowed box, the best few refined
with L-BFGS-B. The box is the unit cube, optionally shrunk to `bounds`, narrowed to a
trust region around an incumbent, and with some coordinates fixed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats.qmc import Sobol

from . import acquisition as acq
from .data import DIMS, LOWER, UPPER, format_query
from .surrogate import Surrogate

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def search_box(cfg: dict, model: Surrogate, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(dim, 2) array of lower/upper bounds for this function's search."""
    dim = X.shape[1]
    box = np.tile([LOWER, UPPER], (dim, 1)).astype(float)
    if cfg.get("bounds"):                                   # e.g. [0.05, 0.95]: keep the search off the edges
        lo, hi = cfg["bounds"]
        box[:, 0] = np.maximum(box[:, 0], lo)
        box[:, 1] = np.minimum(box[:, 1], hi)
    tr = cfg.get("trust_region")
    if tr:
        centre = {"best_mean": lambda: model.best_by_mean()[0],
                  "best_observed": lambda: X[int(np.argmax(y))]}[tr.get("centre", "best_mean")]()
        r = np.broadcast_to(np.asarray(tr["radius"], float), (dim,))
        box[:, 0] = np.maximum(box[:, 0], centre - r)
        box[:, 1] = np.minimum(box[:, 1], centre + r)
    for i, v in (cfg.get("fixed") or {}).items():
        box[int(i)] = [v, v]
    return box


def _score_fn(cfg: dict, model: Surrogate, X: np.ndarray, y: np.ndarray):
    kind = cfg["acquisition"]
    if kind == "ucb":
        beta = float(cfg.get("beta", 1.0))
        return lambda Z: acq.ucb(*model.predict(Z), beta=beta)
    if kind == "ei":
        best = model.best_by_mean()[1]                      # noise-aware incumbent
        xi = float(cfg.get("xi_frac", 0.01)) * float(np.std(y))
        return lambda Z: acq.ei(*model.predict(Z), best=best, xi=xi)
    if kind == "max_mean":
        return lambda Z: model.predict(Z)[0]
    if kind == "max_sd":
        return lambda Z: acq.max_sd(*model.predict(Z))
    if kind == "maximin":                                    # space-filling, model-free
        return lambda Z: cdist(np.atleast_2d(Z), X).min(axis=1)
    raise ValueError(f"unknown acquisition {kind!r}")


def suggest(fid: int, cfg: dict, X: np.ndarray, y: np.ndarray, seed: int = 0,
            n_candidates: int = 4096, n_starts: int = 10) -> dict:
    dim = DIMS[fid]
    model = Surrogate(dim, seed=seed).fit(X, y)
    box = search_box(cfg, model, X, y)
    score = _score_fn(cfg, model, X, y)

    lo, hi = box[:, 0], box[:, 1]
    cands = lo + Sobol(dim, scramble=True, seed=seed).random(n_candidates) * (hi - lo)
    s = score(cands)
    order = np.argsort(s)[::-1][:n_starts]
    best_x, best_s = cands[order[0]], float(s[order[0]])
    for x0 in cands[order]:
        res = minimize(lambda z: -float(score(z[None, :])[0]), x0, method="L-BFGS-B", bounds=box)
        if -res.fun > best_s:
            best_x, best_s = res.x, -float(res.fun)

    query = format_query(best_x)
    xq = np.array([float(t) for t in query.split("-")])     # exactly what gets submitted
    mu, sd = model.predict(xq)
    return {
        "function": fid,
        "query": query,
        "x": xq,
        "pred_mu": float(mu[0]),
        "pred_sd": float(sd[0]),
        "acquisition": cfg["acquisition"],
        "acq_value": best_s,
        "nearest_existing": float(cdist(xq[None, :], X).min()),
        "best_observed": float(y.max()),
        "best_mean": model.best_by_mean()[1],
        "noise_sd": model.noise_sd,
        "reason": cfg.get("reason", "").strip(),
        "model": model,
    }
