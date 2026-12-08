"""
================================================================================
Imperial College London & Emeritus | Post-Graduate Diploma in Machine Learning & AI
Capstone Project: Bayesian Black-Box Optimisation (BBO)
Module 14 / Stage 2: Components 14.1 & 14.2
================================================================================

File:
-----
visualize.py

Description:
------------
Comprehensive data visualization and figure generation engine for the
Bayesian Black-Box Optimization portfolio. Produces publication-quality,
high-resolution plots required by the capstone rubric:

1. Cumulative Optimization Convergence Trajectories (8-panel grid: Functions 1-8).
2. 2D Gaussian Process Posterior Landscapes (Mean, Uncertainty & Acquisition Surface
   for Function 1 and Function 2 with historical query overlays).
3. Weekly Surrogate Prediction Residual Benchmark (e = |y_actual - mu|).

Dependencies:
-------------
- matplotlib, seaborn, numpy, scipy, scikit-learn
- data_manager, models, acquisition, optimizer
"""

import os
import sys
import numpy as np
import matplotlib
# Ensure headless rendering in container and Colab environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import seaborn as sns

# Ensure local imports work seamlessly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_manager import (
    RAW_STARTER_DATA,
    HISTORICAL_FEEDBACK,
    get_dataset,
    get_current_best,
    get_metadata,
    get_residual_benchmark_df
)
from models import GPSurrogate
from acquisition import get_recommended_acquisition
from optimizer import BayesianOptimizer

# Configure clean aesthetic publication styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_convergence_history(
    save_path: str = "convergence_history.png",
    dpi: int = 200,
    show: bool = False
) -> str:
    """
    Generates an 8-panel grid illustrating cumulative optimization progress
    from initial baseline datasets through completed weekly rounds (Weeks 1 and 2).

    Parameters:
    -----------
    save_path : str
        Path where the figure will be saved (PNG).
    dpi : int
        Resolution dots per inch.
    show : bool
        Whether to display interactively (useful in Google Colab).

    Returns:
    --------
    save_path : str
        Path to saved image.
    """
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    axes = axes.flatten()

    cycles = ["Initial Best", "Week 1", "Week 2"]
    cycle_indices = [0, 1, 2]

    for fid in range(1, 9):
        ax = axes[fid - 1]
        meta = get_metadata(fid)
        
        # Gather cumulative bests across cycles
        init_best = np.max(RAW_STARTER_DATA[fid]["y"])
        w1_val = HISTORICAL_FEEDBACK["Week 1"][fid]["y"]
        w2_val = HISTORICAL_FEEDBACK["Week 2"][fid]["y"]
        
        cum_bests = [
            init_best,
            max(init_best, w1_val),
            max(init_best, w1_val, w2_val)
        ]
        eval_points = [init_best, w1_val, w2_val]
        
        # Plot cumulative running best trajectory
        ax.plot(
            cycle_indices,
            cum_bests,
            color="#1f77b4",
            linewidth=2.5,
            marker="o",
            markersize=6,
            label="Cumulative Max Best",
            zorder=3
        )
        
        # Plot individual query evaluation points
        ax.scatter(
            cycle_indices,
            eval_points,
            color="#ff7f0e",
            s=50,
            marker="x",
            linewidth=2,
            label="Round Query Return",
            zorder=4
        )
        
        # Highlight new all-time high discoveries
        if w1_val > init_best:
            ax.scatter(
                [1], [w1_val],
                color="#2ca02c", s=140, marker="*",
                edgecolors="black", linewidth=0.8,
                label="New Peak (W1)", zorder=5
            )
        if w2_val > max(init_best, w1_val):
            ax.scatter(
                [2], [w2_val],
                color="#2ca02c", s=180, marker="*",
                edgecolors="black", linewidth=0.8,
                label="New Peak (W2)", zorder=5
            )

        ax.set_title(
            f"Function {fid} ({meta['dim']}D): {meta['domain']}\nPeak: {cum_bests[-1]:.4f}",
            fontsize=11, fontweight="bold", pad=8
        )
        ax.set_xticks(cycle_indices)
        ax.set_xticklabels(cycles, fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.6)
        
        # Add legend on first subplot
        if fid == 1:
            ax.legend(loc="center right", fontsize=8, framealpha=0.9)

    plt.suptitle(
        "Bayesian Black-Box Optimization: Cumulative Convergence Trajectories (Functions 1–8)",
        fontsize=15, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return save_path


def plot_2d_posterior_landscape(
    function_id: int = 1,
    resolution: int = 100,
    save_path: str = None,
    dpi: int = 180,
    show: bool = False
) -> str:
    """
    Renders an in-depth 3-panel landscape for a 2-dimensional function:
    Panel A: Posterior Mean Surface mu(x)
    Panel B: Posterior Uncertainty Surface sigma(x)
    Panel C: Acquisition Function Landscape alpha(x) with recommended query.

    Parameters:
    -----------
    function_id : int
        Function ID (1 or 2).
    resolution : int
        Grid resolution per axis (default 100x100 = 10,000 points).
    save_path : str
        Output file path. If None, auto-generated based on function_id.
    dpi : int
        Image resolution.
    show : bool
        Whether to display interactively.

    Returns:
    --------
    save_path : str
        Saved figure path.
    """
    if function_id not in [1, 2]:
        raise ValueError(f"plot_2d_posterior_landscape only supports 2D functions (1 or 2), got {function_id}.")

    if save_path is None:
        save_path = f"function_{function_id}_posterior_landscape.png"

    # Ingest data up to Week 2
    X_hist, y_hist = get_dataset(function_id, include_weekly=True, up_to_week=2)
    meta = get_metadata(function_id)

    # Train GP Surrogate
    surrogate = GPSurrogate(dim=2).fit(X_hist, y_hist)

    # Compute acquisition function
    y_best = np.max(y_hist)
    acq_func = get_recommended_acquisition(function_id=function_id, week_number=3, y_best=y_best)

    # Generate regular 2D evaluation grid
    grid_1d = np.linspace(0.0, 1.0, resolution)
    X1, X2 = np.meshgrid(grid_1d, grid_1d)
    X_eval = np.column_stack([X1.ravel(), X2.ravel()])

    # Predict posterior mean, uncertainty, and acquisition scores
    mu, sigma = surrogate.predict(X_eval, return_std=True)
    acq_scores = acq_func(mu, sigma)

    MU = mu.reshape(X1.shape)
    SIGMA = sigma.reshape(X1.shape)
    ACQ = acq_scores.reshape(X1.shape)

    # Extract historical points
    X_init = RAW_STARTER_DATA[function_id]["X"]
    w1_x = HISTORICAL_FEEDBACK["Week 1"][function_id]["x"]
    w2_x = HISTORICAL_FEEDBACK["Week 2"][function_id]["x"]

    # Calculate optimal candidate query for Week 3
    best_idx = np.argmax(acq_scores)
    w3_rec_x = X_eval[best_idx]

    # Create 3-panel figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))

    # --- Panel 1: Posterior Mean ---
    cmap_mean = "viridis" if function_id == 2 else "plasma"
    cf1 = ax1.contourf(X1, X2, MU, levels=30, cmap=cmap_mean)
    cbar1 = fig.colorbar(cf1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label(r"Posterior Mean $\mu(\mathbf{x})$", fontsize=9)
    ax1.scatter(X_init[:, 0], X_init[:, 1], c="#ffffff", edgecolors="#000000", s=35, label="Initial Datapoints", zorder=4)
    ax1.scatter(w1_x[0], w1_x[1], c="#00ffcc", edgecolors="#000000", s=80, marker="D", label="Week 1 Query", zorder=5)
    ax1.scatter(w2_x[0], w2_x[1], c="#ff00ff", edgecolors="#000000", s=80, marker="s", label="Week 2 Query", zorder=5)
    title_p1 = r"A. Posterior Mean $\mu(\mathbf{x})$" + "\n" + str(meta["domain"])
    ax1.set_title(title_p1, fontsize=11, fontweight="bold")
    ax1.set_xlabel("$x_0$", fontsize=10)
    ax1.set_ylabel("$x_1$", fontsize=10)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # --- Panel 2: Posterior Uncertainty ---
    cf2 = ax2.contourf(X1, X2, SIGMA, levels=30, cmap="cividis")
    cbar2 = fig.colorbar(cf2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label(r"Uncertainty $\sigma(\mathbf{x})$", fontsize=9)
    ax2.scatter(X_hist[:, 0], X_hist[:, 1], c="#ffffff", edgecolors="#333333", s=25, alpha=0.7, label="Evaluated Points", zorder=4)
    title_p2 = r"B. Posterior Uncertainty $\sigma(\mathbf{x})$" + "\n(Epistemic Variance Profile)"
    ax2.set_title(title_p2, fontsize=11, fontweight="bold")
    ax2.set_xlabel("$x_0$", fontsize=10)
    ax2.set_ylabel("$x_1$", fontsize=10)
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # --- Panel 3: Acquisition Function Surface ---
    cf3 = ax3.contourf(X1, X2, ACQ, levels=30, cmap="magma")
    cbar3 = fig.colorbar(cf3, ax=ax3, fraction=0.046, pad=0.04)
    cbar3.set_label(f"Acquisition Score ({acq_func.name})", fontsize=9)
    ax3.scatter(
        w3_rec_x[0], w3_rec_x[1],
        c="#ffff00", edgecolors="#000000", s=180, marker="*",
        label=f"Next Query: [{w3_rec_x[0]:.4f}, {w3_rec_x[1]:.4f}]",
        zorder=6
    )
    title_p3 = r"C. Acquisition Landscape $\alpha(\mathbf{x})$" + f"\nPolicy: {acq_func.name}"
    ax3.set_title(title_p3, fontsize=11, fontweight="bold")
    ax3.set_xlabel("$x_0$", fontsize=10)
    ax3.set_ylabel("$x_1$", fontsize=10)
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.9)

    plt.suptitle(
        f"Function {function_id} (2D) - Gaussian Process Posterior & Acquisition Analysis",
        fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return save_path


def plot_residual_benchmark(
    save_path: str = "residual_benchmark.png",
    dpi: int = 180,
    show: bool = False
) -> str:
    """
    Renders a grouped comparison bar chart of surrogate prediction residuals
    (e = |y_actual - mu|) across Functions 1 through 8 for Weeks 1 and 2.

    Parameters:
    -----------
    save_path : str
        Output file path.
    dpi : int
        Resolution dots per inch.
    show : bool
        Whether to display interactively.

    Returns:
    --------
    save_path : str
        Path of saved figure.
    """
    df_res = get_residual_benchmark_df()

    w1_df = df_res[df_res["Cycle"] == "Week 1"].copy().reset_index(drop=True)
    w2_df = df_res[df_res["Cycle"] == "Week 2"].copy().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    x_indices = np.arange(1, 9)
    width = 0.35

    w1_errors = w1_df["Residual Error (e)"].values
    w2_errors = w2_df["Residual Error (e)"].values

    rects1 = ax.bar(x_indices - width / 2, w1_errors, width, label="Week 1 Residual Error ($e$)", color="#3498db", alpha=0.85)
    rects2 = ax.bar(x_indices + width / 2, w2_errors, width, label="Week 2 Residual Error ($e$)", color="#e74c3c", alpha=0.85)

    ax.set_yscale("log")
    ax.set_ylabel(r"Absolute Prediction Error $|y_{\mathrm{actual}} - \mu|$ (Log Scale)", fontsize=11)
    ax.set_xlabel("Objective Function", fontsize=11)
    ax.set_title("Surrogate Prediction Fidelity: Residual Error Benchmark by Function", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x_indices)
    ax.set_xticklabels([f"F{i}\n({get_metadata(i)['dim']}D)" for i in x_indices], fontsize=10)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    w1_mae = np.mean(w1_errors)
    ax.axhline(w1_mae, color="#2980b9", linestyle=":", linewidth=1.5, label=f"Week 1 MAE: {w1_mae:.2f}")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return save_path


def generate_all_portfolio_figures(output_dir: str = ".") -> dict:
    """
    Convenience function that generates and saves all portfolio visualizations.

    Returns:
    --------
    paths : dict
        Mapping of visualization name to saved file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    print("Generating convergence history plot...")
    paths["convergence"] = plot_convergence_history(
        save_path=os.path.join(output_dir, "convergence_history.png")
    )
    print(f"✓ Saved {paths['convergence']}")

    print("Generating Function 1 (2D) posterior landscape...")
    paths["f1_landscape"] = plot_2d_posterior_landscape(
        function_id=1,
        save_path=os.path.join(output_dir, "function_1_posterior_landscape.png")
    )
    print(f"✓ Saved {paths['f1_landscape']}")

    print("Generating Function 2 (2D) posterior landscape...")
    paths["f2_landscape"] = plot_2d_posterior_landscape(
        function_id=2,
        save_path=os.path.join(output_dir, "function_2_posterior_landscape.png")
    )
    print(f"✓ Saved {paths['f2_landscape']}")

    print("Generating residual benchmark comparison...")
    paths["residuals"] = plot_residual_benchmark(
        save_path=os.path.join(output_dir, "residual_benchmark.png")
    )
    print(f"✓ Saved {paths['residuals']}")

    print("✅ All portfolio visualizations generated successfully!")
    return paths


if __name__ == "__main__":
    print("=================================================================")
    print("Testing visualize.py: Generating Complete Portfolio Plot Suite   ")
    print("=================================================================")
    paths = generate_all_portfolio_figures(output_dir="/workspace/scratch/figures")
    for name, p in paths.items():
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Plot {name} failed to generate!"
        print(f"  - {name}: {os.path.getsize(p):,} bytes")
    print("\n✅ All visualize.py tests passed successfully!")
