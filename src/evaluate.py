

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from config import FIGURES_DIR, MODEL_COMPARISON_PATH, RANDOM_STATE


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute held-out test MAE, RMSE, and R^2."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_model_comparison(
    results: list[dict[str, Any]],
    output_path: Path = MODEL_COMPARISON_PATH,
) -> pd.DataFrame:
    """Save sorted model evaluation comparison table to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df = pd.DataFrame(results).sort_values(
        by=["rmse", "mae"], ascending=[True, True]
    ).reset_index(drop=True)
    comparison_df.to_csv(output_path, index=False)
    return comparison_df


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "06_model_comparison.png",
) -> Path:
    """Plot MAE, RMSE, and R^2 comparison charts across trained regression models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    models = comparison_df["model"]
    palette = sns.color_palette("viridis", n_colors=len(models))

    for ax, metric, title, fmt in [
        (axes[0], "mae", "Test MAE (INR) - Lower is Better", "{:,.0f}"),
        (axes[1], "rmse", "Test RMSE (INR) - Lower is Better", "{:,.0f}"),
        (axes[2], "r2", "Test R² Score - Higher is Better", "{:.4f}"),
    ]:
        bars = ax.bar(models, comparison_df[metric], color=palette)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        for bar, val in zip(bars, comparison_df[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    if comparison_df["r2"].min() > 0.5:
        axes[2].set_ylim(max(0.0, comparison_df["r2"].min() - 0.05), 1.02)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_actual_vs_predicted_and_residuals(
    predictions_by_model: dict[str, np.ndarray],
    y_test: pd.Series | np.ndarray,
    actual_vs_pred_path: Path = FIGURES_DIR / "07_actual_vs_predicted.png",
    residuals_path: Path = FIGURES_DIR / "08_residual_plots.png",
    sample_size: int = 12000,
) -> tuple[Path, Path]:
    """Generate actual-vs-predicted and residual diagnostic plots for all models."""
    actual_vs_pred_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    y_arr = np.asarray(y_test, dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)
    if len(y_arr) > sample_size:
        idx = rng.choice(len(y_arr), size=sample_size, replace=False)
    else:
        idx = np.arange(len(y_arr))

    n_models = len(predictions_by_model)
    ncols = 2
    nrows = int(np.ceil(n_models / ncols))

    # 1. Actual vs Predicted
    fig1, axes1 = plt.subplots(nrows, ncols, figsize=(13, 5 * nrows))
    axes1_flat = np.atleast_1d(axes1).ravel()
    y_min, y_max = float(y_arr.min()), float(y_arr.max())

    for ax, (model_name, y_pred) in zip(axes1_flat, predictions_by_model.items()):
        y_pred_arr = np.asarray(y_pred, dtype=float)
        metrics = compute_regression_metrics(y_arr, y_pred_arr)
        ax.scatter(y_arr[idx], y_pred_arr[idx], alpha=0.25, s=12, color="#0284c7")
        ax.plot([y_min, y_max], [y_min, y_max], "r--", linewidth=1.5, label="Ideal y = x")
        ax.set_title(f"{model_name} (R² = {metrics['r2']:.4f}, RMSE = {metrics['rmse']:,.0f})")
        ax.set_xlabel("Actual Price (INR)")
        ax.set_ylabel("Predicted Price (INR)")
        ax.legend(loc="upper left")

    for ax in axes1_flat[n_models:]:
        ax.set_visible(False)

    plt.tight_layout()
    fig1.savefig(actual_vs_pred_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # 2. Residual Plots
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(13, 5 * nrows))
    axes2_flat = np.atleast_1d(axes2).ravel()

    for ax, (model_name, y_pred) in zip(axes2_flat, predictions_by_model.items()):
        y_pred_arr = np.asarray(y_pred, dtype=float)
        residuals = y_arr - y_pred_arr
        ax.scatter(y_pred_arr[idx], residuals[idx], alpha=0.25, s=12, color="#7c3aed")
        ax.axhline(0.0, color="red", linestyle="--", linewidth=1.5)
        ax.set_title(f"{model_name} Residuals (MAE = {np.mean(np.abs(residuals)):,.0f})")
        ax.set_xlabel("Predicted Price (INR)")
        ax.set_ylabel("Residual (Actual - Predicted)")

    for ax in axes2_flat[n_models:]:
        ax.set_visible(False)

    plt.tight_layout()
    fig2.savefig(residuals_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return actual_vs_pred_path, residuals_path
