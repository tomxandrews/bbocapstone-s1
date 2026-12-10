"""Check that the latest week in data/predictions_log.csv is reproduced by the current code, data and config.

    python scripts/check_predictions.py            # exits 1 if any logged query moved by more than --tol

On the machine that logged them the queries match exactly. On another machine (e.g. CI), different
linear-algebra libraries shift the GP fit and the L-BFGS-B refinement in the last digits, which can move
a query by up to a few 1e-4, so the check allows a small tolerance per input (default 0.005). A config
or code change that alters the strategy moves queries much further than that.

Run after editing config.yaml or the code: if this fails, either the change was unintended
or the week's queries need re-logging with `scripts/suggest_next.py --week N --log`.
"""
import sys

import argparse

import numpy as np
import pandas as pd

from bbo import get_dataset, load_config, parse_query, suggest
from bbo.data import DATA_DIR


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tol", type=float, default=0.005, help="largest allowed change in any input")
    tol = ap.parse_args().tol
    log = pd.read_csv(DATA_DIR / "predictions_log.csv", dtype={"query": str})
    week = int(log["week"].max())
    cfg = load_config()
    bad = 0
    for _, row in log[log["week"] == week].iterrows():
        fid = int(row["function"])
        X, y = get_dataset(fid, up_to_week=week - 1)
        q = suggest(fid, cfg[fid], X, y)["query"]
        shift = float(np.max(np.abs(parse_query(q) - parse_query(row["query"]))))
        ok = shift <= tol
        bad += not ok
        tag = "same" if q == row["query"] else ("ok  " if ok else "DIFF")
        print(f"W{week} F{fid}  {tag}  logged {row['query']}" + ("" if tag == "same" else f"  now {q}  (max shift {shift:.2g})"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
