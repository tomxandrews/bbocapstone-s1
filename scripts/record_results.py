"""Add one week's portal results to data/submissions_log.csv, with checks, and compare them with the logged forecasts.

    python scripts/record_results.py --week 12 --file week12.csv               # check only (dry run)
    python scripts/record_results.py --week 12 --file week12.csv --write       # append to the log

The results file has one row per function, in the portal's formats:

    function,input,output
    1,0.421062-0.463561,1.23e-05
    2,0.694824-0.000000,0.6102
    ...

Checks: the week is the next one in the log, all eight functions are present once, each input has
the right number of six-decimal values in [0, 0.999999], and each output is a finite number. An input
that differs from the query logged in data/predictions_log.csv is reported, not refused (you may have
edited a query by hand before submitting).
"""
import argparse
import math
import sys
from datetime import datetime, timezone

import pandas as pd

from bbo import DIMS, parse_query, validate_query
from bbo.data import DATA_DIR, SUBMISSIONS_CSV

PRED_LOG = DATA_DIR / "predictions_log.csv"


def read_results(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"input": str}, float_precision="round_trip")
    missing = {"function", "input", "output"} - set(df.columns)
    if missing:
        raise ValueError(f"results file needs columns function,input,output; missing {sorted(missing)}")
    df["input"] = df["input"].str.strip()
    return df


def check(df: pd.DataFrame, week: int, log: pd.DataFrame) -> list[str]:
    errs = []
    last = int(log["week"].max())
    if week != last + 1:
        errs.append(f"week {week} is not the next week (log ends at week {last})")
    funcs = df["function"].tolist()
    if sorted(funcs) != sorted(DIMS):
        errs.append(f"need each of functions 1-8 exactly once, got {funcs}")
    for _, r in df.iterrows():
        f = int(r["function"])
        if f not in DIMS:
            continue
        if not validate_query(r["input"], DIMS[f]):
            errs.append(f"F{f}: input {r['input']!r} is not {DIMS[f]} six-decimal values in [0, 0.999999]")
        try:
            ok = math.isfinite(float(r["output"]))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            errs.append(f"F{f}: output {r['output']!r} is not a finite number")
    return errs


def compare_with_forecasts(df: pd.DataFrame, week: int) -> None:
    if not PRED_LOG.exists():
        return
    pred = pd.read_csv(PRED_LOG, dtype={"query": str})
    pred = pred[pred["week"] == week].set_index("function")
    if pred.empty:
        print(f"No logged forecasts for week {week}.")
        return
    print(f"\nWeek {week} results against the logged forecasts:")
    print(f"{'':4}{'forecast mu':>14}{'sd':>10}{'actual':>14}{'error in sds':>14}  note")
    for _, r in df.sort_values("function").iterrows():
        f = int(r["function"])
        if f not in pred.index:
            continue
        p = pred.loc[f]
        z = (float(r["output"]) - p["pred_mu"]) / p["pred_sd"]
        note = "" if r["input"] == p["query"] else f"input differs from logged query {p['query']}"
        print(f"F{f:<3}{p['pred_mu']:>14.6g}{p['pred_sd']:>10.3g}{float(r['output']):>14.6g}{z:>14.2f}  {note}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--file", required=True, help="CSV with columns function,input,output")
    ap.add_argument("--processed-at", help="portal processing time, ISO 8601 UTC (default: now)")
    ap.add_argument("--write", action="store_true", help="append to data/submissions_log.csv (default: check only)")
    args = ap.parse_args()

    df = read_results(args.file)
    log = pd.read_csv(SUBMISSIONS_CSV, dtype=str)
    log["week"] = log["week"].astype(int)
    errs = check(df, args.week, log)
    if errs:
        print("Not recorded:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1

    compare_with_forecasts(df, args.week)

    stamp = args.processed_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = [{"week": args.week, "processed_at_utc": stamp, "function": int(r["function"]),
             "input_values": "[" + ", ".join(f"{v:.6f}" for v in parse_query(r["input"])) + "]",
             "output_value": repr(float(r["output"]))}
            for _, r in df.sort_values("function").iterrows()]
    if args.write:
        pd.DataFrame(rows).to_csv(SUBMISSIONS_CSV, mode="a", header=False, index=False)
        print(f"\nAppended week {args.week} ({len(rows)} rows) to {SUBMISSIONS_CSV.name}.")
    else:
        print(f"\nChecks passed. Dry run: re-run with --write to append week {args.week}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
