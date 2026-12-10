"""
================================================================================
Imperial College London & Emeritus | Post-Graduate Diploma in Machine Learning & AI
Capstone Project: Bayesian Black-Box Optimisation (BBO) (bbo-capstone)
Execution Pipeline: run_optimization.py (Cycle 11 Release)
================================================================================
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_manager import (
    get_dataset,
    get_current_best,
    get_metadata,
    get_residual_benchmark_df,
    export_summary_dataframe,
)
from visualize import generate_convergence_figures

OFFICIAL_WEEK_11_SUBMISSIONS = {
    1: "0.637265-0.752000",
    2: "0.695241-0.008000",
    3: "0.999999-0.588251-0.865000",
    4: "0.408000-0.414192-0.392000-0.452000",
    5: "0.999999-0.030000-0.999999-0.999999",
    6: "0.510000-0.355000-0.645000-0.685000-0.019000",
    7: "0.000000-0.175000-0.593670-0.240000-0.340000-0.714081",
    8: "0.095000-0.135000-0.115000-0.180000-0.999999-0.575000-0.236961-0.200000",
}


def main():
    parser = argparse.ArgumentParser(description="Run BBO Capstone Pipeline (Full 11-Week Dataset)")
    parser.add_argument("--week", type=int, default=11, help="Up-to-week dataset scope (default: 11)")
    parser.add_argument("--generate-plots", action="store_true", help="Generate convergence PNGs")
    args = parser.parse_args()

    print("=================================================================")
    print(f"BBO CAPSTONE PIPELINE — CYCLE {args.week} SUMMARY (N = 263)")
    print("=================================================================")
    summary_df = export_summary_dataframe(up_to_week=args.week)
    print(summary_df[["Function", "Dim", "N Logged", "Initial Best y", "Current Best y", "Current Best Vector"]].to_string(index=False))

    print("\n--- RESIDUAL BENCHMARK (WEEKS 1, 2, 3, 10, 11) ---")
    res_df = get_residual_benchmark_df()
    print(res_df.groupby("Cycle")["Residual Error (e)"].mean().to_string())

    print(f"\n--- OFFICIAL WEEK {args.week} PORTAL SUBMISSIONS ---")
    for fid, coord in OFFICIAL_WEEK_11_SUBMISSIONS.items():
        meta = get_metadata(fid)
        print(f"Function {fid} ({meta['dim']}D): {coord}")

    if args.generate_plots:
        p1, p2 = generate_convergence_figures(".")
        print(f"\nGenerated convergence figures:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
