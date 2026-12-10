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


ACQUISITIONS = {"ucb", "ei", "max_mean", "max_sd", "maximin"}
KEYS = {"acquisition", "reason", "beta", "xi_frac", "trust_region", "fixed", "bounds", "max_noise"}
ONLY_FOR = {"beta": "ucb", "xi_frac": "ei"}


def validate_config(cfg: dict) -> dict:
    """Raise ValueError on anything config.yaml should not contain, so a typo can't be silently ignored."""
    errs = []
    if not isinstance(cfg, dict) or set(cfg) != set(DIMS):
        raise ValueError(f"config must have exactly the functions {sorted(DIMS)}, got {sorted(cfg or [])}")
    for fid, c in cfg.items():
        dim, where = DIMS[fid], f"function {fid}"
        if not isinstance(c, dict):
            errs.append(f"{where}: expected a mapping")
            continue
        for k in sorted(set(c) - KEYS):
            errs.append(f"{where}: unknown key {k!r} (allowed: {', '.join(sorted(KEYS))})")
        acq = c.get("acquisition")
        if acq not in ACQUISITIONS:
            errs.append(f"{where}: acquisition must be one of {sorted(ACQUISITIONS)}, got {acq!r}")
        for k, a in ONLY_FOR.items():
            if k in c and acq != a:
                errs.append(f"{where}: {k!r} only applies to acquisition {a!r}")
        if not str(c.get("reason", "")).strip():
            errs.append(f"{where}: every function needs a written reason")
        if "beta" in c and not float(c["beta"]) >= 0:
            errs.append(f"{where}: beta must be >= 0")
        if "xi_frac" in c and not float(c["xi_frac"]) >= 0:
            errs.append(f"{where}: xi_frac must be >= 0")
        if "max_noise" in c and not 0 < float(c["max_noise"]) <= 1:
            errs.append(f"{where}: max_noise must be in (0, 1]")
        if "bounds" in c:
            b = c["bounds"]
            if not (isinstance(b, list) and len(b) == 2 and 0 <= b[0] < b[1] <= 1):
                errs.append(f"{where}: bounds must be [lo, hi] with 0 <= lo < hi <= 1")
        tr = c.get("trust_region")
        if tr is not None:
            if not isinstance(tr, dict) or set(tr) - {"centre", "radius"} or "radius" not in tr:
                errs.append(f"{where}: trust_region takes radius and optional centre")
            else:
                if tr.get("centre", "best_mean") not in {"best_mean", "best_observed"}:
                    errs.append(f"{where}: trust_region centre must be best_mean or best_observed")
                r = np.atleast_1d(np.asarray(tr["radius"], float))
                if r.size not in (1, dim) or not np.all(r > 0):
                    errs.append(f"{where}: trust_region radius must be > 0, one value or {dim}")
        for i, v in (c.get("fixed") or {}).items():
            if not (isinstance(i, int) and 0 <= i < dim):
                errs.append(f"{where}: fixed index {i!r} out of range 0-{dim - 1} (indices are 0-based)")
            if not LOWER <= float(v) <= UPPER:
                errs.append(f"{where}: fixed value {v} outside [{LOWER}, {UPPER}]")
    if errs:
        raise ValueError("config.yaml problems:\n  " + "\n  ".join(errs))
    return cfg


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path) as f:
        return validate_config(yaml.safe_load(f))


def model_options(cfg: dict) -> dict:
    """Surrogate keyword arguments from one function's config entry."""
    return {"max_noise": cfg["max_noise"]} if "max_noise" in cfg else {}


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
    model = Surrogate(dim, seed=seed, **model_options(cfg)).fit(X, y)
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
