"""Summaries used in the notebook and docs: real forecast checks, kernel comparison, final answers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DATA_DIR, DIMS, get_dataset, load_submissions
from .surrogate import Surrogate

PRED_LOG = DATA_DIR / "predictions_log.csv"

# Functions whose Week 1 repeat of a starter point differed by more than 0.005 (see the notebook, section 3).
NOISY = {2, 3, 6}

KERNELS = {"Matern 5/2": 2.5, "Matern 3/2": 1.5, "RBF": np.inf}


def forecast_check() -> pd.DataFrame:
    """Every logged forecast that has a result: the forecasts made at the time, not refits."""
    pred = pd.read_csv(PRED_LOG, dtype={"query": str})
    subs = load_submissions()
    subs["query_submitted"] = subs["x"].apply(lambda x: "-".join(f"{v:.6f}" for v in x))
    df = pred.merge(subs[["week", "function", "query_submitted", "y"]], on=["week", "function"])
    df["error in sds"] = (df["y"] - df["pred_mu"]) / df["pred_sd"]
    df["as logged"] = df["query"] == df["query_submitted"]
    return df[["week", "function", "query", "acquisition", "pred_mu", "pred_sd", "y", "error in sds", "as logged"]]


def kernel_comparison(model_kwargs: dict | None = None) -> pd.DataFrame:
    """Leave-one-out RMSE (as a fraction of the output sd) and log marginal likelihood per kernel."""
    rows = []
    for f in DIMS:
        X, y = get_dataset(f)
        row = {"function": f}
        for name, nu in KERNELS.items():
            m = Surrogate(DIMS[f], nu=nu, **((model_kwargs or {}).get(f, {}))).fit(X, y)
            e = m.loo_errors()
            row[f"{name} LOO"] = float(np.sqrt(np.mean(e ** 2)) / y.std())
            row[f"{name} logML"] = float(m.gp.log_marginal_likelihood_value_)
        rows.append(row)
    return pd.DataFrame(rows).set_index("function")


def final_answers(models: dict[int, Surrogate]) -> pd.DataFrame:
    """The point reported as each function's answer, and why.

    Deterministic functions: the best observation (it is a measured value, no luck involved).
    Noisy functions (F2, F3, F6): the observed point with the highest posterior mean. If another observed
    point more than 0.1 away is statistically tied with it (posterior mean within a quarter of the noise
    sd), the model cannot separate the two regions; then take the region with more observations within
    0.1, and the highest posterior mean inside it. This is what settles F3.
    """
    answers = []
    for f, m in models.items():
        X, y = m.X, m.y
        mu, sd = m.predict(X)
        i_obs, i_mean = int(np.argmax(y)), int(np.argmax(mu))

        def near(j):
            return np.linalg.norm(X - X[j], axis=1) < 0.1

        if f not in NOISY:
            pick, why = i_obs, "deterministic: best measured value"
        else:
            tied = np.where(mu >= mu[i_mean] - 0.25 * m.noise_sd)[0]
            rivals = [int(j) for j in tied if not near(i_mean)[j]]
            if not rivals:
                pick, why = i_mean, "noisy: highest posterior mean"
            else:
                region = max([i_mean] + rivals, key=lambda j: int(near(j).sum()))
                inside = np.where(near(region))[0]
                pick = int(inside[np.argmax(mu[inside])])
                why = (f"noisy: posterior mean tied between regions (within {0.25 * m.noise_sd:.2g}); "
                       f"took the region with more data ({int(near(region).sum())} points within 0.1)")
        answers.append({"function": f, "answer": "-".join(f"{v:.6f}" for v in X[pick]), "observed y": y[pick],
                        "posterior mean": mu[pick], "posterior sd": sd[pick], "best observed y": y[i_obs],
                        "reason": why})
    return pd.DataFrame(answers).set_index("function")
