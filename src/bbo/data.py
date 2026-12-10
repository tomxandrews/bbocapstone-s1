"""Load the starter data and the weekly submissions log, and handle portal strings.

The submissions CSV (data/submissions_log.csv) is the single source of truth for
every weekly query and its returned output.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SUBMISSIONS_CSV = DATA_DIR / "submissions_log.csv"

DIMS = {1: 2, 2: 2, 3: 3, 4: 4, 5: 4, 6: 5, 7: 6, 8: 8}
LOWER, UPPER = 0.0, 0.999999


def load_starter(fid: int) -> tuple[np.ndarray, np.ndarray]:
    """Initial points supplied with the challenge for function `fid`."""
    df = pd.read_csv(DATA_DIR / "starter" / f"function_{fid}.csv")
    return df.drop(columns="y").to_numpy(float), df["y"].to_numpy(float)


def load_submissions(path: Path | str = SUBMISSIONS_CSV) -> pd.DataFrame:
    """Weekly submissions: one row per (week, function) with `x` as a numpy array."""
    df = pd.read_csv(path)
    df["x"] = df["input_values"].apply(lambda s: np.array(ast.literal_eval(s), dtype=float))
    df = df.rename(columns={"output_value": "y"})
    return df[["week", "function", "processed_at_utc", "x", "y"]].sort_values(["week", "function"]).reset_index(drop=True)


def get_dataset(fid: int, up_to_week: int | None = None, path: Path | str = SUBMISSIONS_CSV,
                include_starter: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Starter points plus every submission up to and including `up_to_week` (all weeks if None)."""
    if fid not in DIMS:
        raise ValueError(f"function must be 1-8, got {fid}")
    X, y = load_starter(fid) if include_starter else (np.empty((0, DIMS[fid])), np.empty(0))
    subs = load_submissions(path)
    subs = subs[subs["function"] == fid]
    if up_to_week is not None:
        subs = subs[subs["week"] <= up_to_week]
    if len(subs):
        X = np.vstack([X, np.stack(subs["x"].to_list())])
        y = np.concatenate([y, subs["y"].to_numpy(float)])
    return X, y


def format_query(x) -> str:
    """Portal format: six decimals, hyphen-separated, clipped to [0, 0.999999]."""
    x = np.clip(np.asarray(x, float), LOWER, UPPER)
    return "-".join(f"{v:.6f}" for v in x)


def parse_query(s: str) -> np.ndarray:
    return np.array([float(t) for t in s.strip().split("-")])


def validate_query(s: str, dim: int) -> bool:
    parts = s.split("-")
    if len(parts) != dim:
        return False
    for p in parts:
        if not p.startswith("0.") or len(p.split(".")[1]) != 6:
            return False
        if not LOWER <= float(p) <= UPPER:
            return False
    return True
