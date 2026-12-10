"""
================================================================================
Imperial College London & Emeritus | Post-Graduate Diploma in Machine Learning & AI
Capstone Project: Bayesian Black-Box Optimisation (BBO)
Visualization Engine: visualize.py (Full 11-Week Trajectory)
================================================================================
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_manager import (
    RAW_STARTER_DATA,
    HISTORICAL_FEEDBACK,
    get_metadata,
)

HOUSE_DIR = "/workspace/skill_scripts/data-craft"
if os.path.isdir(HOUSE_DIR):
    sys.path.insert(0, HOUSE_DIR)
    import house
    from house import theme, color as C
    USE_HOUSE = True
else:
    USE_HOUSE = False


def _plot_function_group(fids, headline: str, subtitle: str, save_path: str):
    if USE_HOUSE:
        theme.apply("report")
        primary_col = C.OKABE_ITO[0]
        accent_col = C.POSITIVE
        eval_col = C.MUTE2
    else:
        primary_col = "#0072b2"
        accent_col = "#009e73"
        eval_col = "#999999"

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    axes = axes.flatten()

    x_labels = ["Base"] + [f"W{w}" for w in range(1, 12)]
    x_actual = np.arange(12)

    for idx, fid in enumerate(fids):
        ax = axes[idx]
        meta = get_metadata(fid)
        init_best = float(np.max(RAW_STARTER_DATA[fid]["y"]))
        weekly_vals = [float(HISTORICAL_FEEDBACK[f"Week {w}"][fid]["y"]) for w in range(1, 12)]
        evals = [init_best] + weekly_vals
        cum_best = []
        running = -np.inf
        for v in evals:
            running = max(running, v)
            cum_best.append(running)

        ax.plot(
            x_actual, cum_best, color=primary_col, linewidth=2.4,
            marker="o", markersize=5, label="Cumulative Best" if idx == 0 else None, zorder=3
        )
        ax.scatter(
            x_actual, evals, color=eval_col, s=34, zorder=4,
            label="Cycle Output" if idx == 0 else None
        )

        best_val = max(evals)
        best_idx = int(np.argmax(evals))
        ax.scatter([best_idx], [best_val], color=accent_col, s=75, zorder=5,
                   label="All-Time Peak" if idx == 0 else None)

        def _fmt_val(v: float) -> str:
            if abs(v) >= 100:
                return f"{v:,.1f}"
            if abs(v) < 1e-4 and v != 0:
                return f"{v:.2e}"
            return f"{v:.4f}"

        ax.annotate(
            _fmt_val(init_best), (0, init_best),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#4d4d4d"
        )
        ax.annotate(
            f"Peak ({x_labels[best_idx]}): {_fmt_val(best_val)}", (best_idx, best_val),
            textcoords="offset points", xytext=(-6, 10), ha="center", fontsize=8.5,
            fontweight="bold", color=accent_col
        )

        ax.set_xticks(x_actual)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_title(f"F{fid} ({meta['dim']}D): {meta['domain']}", fontsize=10.5, fontweight="bold", loc="left")
        ax.set_ylabel("Objective Value (y)", fontsize=9.5)
        ax.margins(y=0.22, x=0.06)
        if USE_HOUSE:
            theme.declutter(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper right", ncol=3, frameon=False, fontsize=9)

    if USE_HOUSE:
        theme.title(fig, headline, subtitle)
        theme.source(fig, "Source: bbo_capstone_submissions_log.csv & RAW_STARTER_DATA (Weeks 1-11, N=263)")
        house.save(fig, save_path)
    else:
        fig.suptitle(f"{headline}\n{subtitle}", fontsize=13, fontweight="bold", x=0.04, ha="left")
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.close(fig)
    return save_path


def generate_convergence_figures(out_dir: str = "."):
    os.makedirs(out_dir, exist_ok=True)
    p1 = _plot_function_group(
        [1, 2, 3, 4],
        "F3 Hit a New Peak (-0.0266) in W11 While F4 (+0.2334) and F2 (0.6697) Held Records",
        "Cumulative best & weekly outputs across all 11 cycles (Functions 1-4)",
        os.path.join(out_dir, "convergence_f1_f4.png"),
    )
    p2 = _plot_function_group(
        [5, 6, 7, 8],
        "F5 (4,440.5), F7 (2.6098), and F8 (9.9538) All Set New Records in Week 11",
        "Cumulative best & weekly outputs across all 11 cycles (Functions 5-8)",
        os.path.join(out_dir, "convergence_f5_f8.png"),
    )
    return p1, p2


if __name__ == "__main__":
    p1, p2 = generate_convergence_figures(".")
    print(f"Saved: {p1}, {p2}")
