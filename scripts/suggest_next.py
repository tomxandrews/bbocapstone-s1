"""Suggest next week's queries for all eight functions.

    python scripts/suggest_next.py --week 12            # print queries
    python scripts/suggest_next.py --week 12 --log      # also append to data/predictions_log.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bbo import DIMS, get_dataset, load_config, suggest, validate_query  # noqa: E402

PRED_LOG = ROOT / "data" / "predictions_log.csv"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--week", type=int, required=True, help="week being chosen; uses data up to week-1")
    p.add_argument("--functions", type=int, nargs="*", default=list(DIMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", action="store_true", help="append predictions to data/predictions_log.csv")
    args = p.parse_args()

    cfg = load_config()
    rows = []
    for fid in args.functions:
        X, y = get_dataset(fid, up_to_week=args.week - 1)
        r = suggest(fid, cfg[fid], X, y, seed=args.seed)
        assert validate_query(r["query"], DIMS[fid])
        print(f"F{fid} ({DIMS[fid]}D) n={len(y):>2}  {r['query']}")
        print(f"      {r['acquisition']:<9} mu={r['pred_mu']:.6g}  sd={r['pred_sd']:.3g}  "
              f"best obs={r['best_observed']:.6g}  best mean={r['best_mean']:.6g}  "
              f"nearest point={r['nearest_existing']:.3f}")
        rows.append({"week": args.week, "function": fid, "query": r["query"],
                     "acquisition": r["acquisition"], "pred_mu": r["pred_mu"], "pred_sd": r["pred_sd"],
                     "best_observed": r["best_observed"], "best_mean": r["best_mean"], "reason": r["reason"]})

    if args.log:
        new = pd.DataFrame(rows)
        if PRED_LOG.exists():
            old = pd.read_csv(PRED_LOG, float_precision="round_trip")  # no last-digit churn on rewrite
            old = old[~((old["week"] == args.week) & old["function"].isin(args.functions))]
            new = pd.concat([old, new]).sort_values(["week", "function"])
        new.to_csv(PRED_LOG, index=False)
        print(f"\nLogged to {PRED_LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
