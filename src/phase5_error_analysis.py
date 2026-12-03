"""Phase 5: Post-freeze descriptive error analysis and robustness diagnostics on the held-out test set."""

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

from config import (
    DATASET_PATH,
    PHASE5_FIGURES_DIR,
    PHASE5_REPORTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_dataset
from src.phase5_final_evaluation import verify_frozen_phase4_artifact
from src.preprocessing import clean_raw_dataframe, split_train_test


def _segment_metrics(df: pd.DataFrame, group_type: str, group_col: str) -> list[dict[str, Any]]:
    """Compute descriptive MAE, RMSE, median AE, bias, and P95 abs error per segment."""
    rows: list[dict[str, Any]] = []
    for group_val, sub in df.groupby(group_col, observed=True):
        y_true = sub["actual_price"].to_numpy(dtype=float)
        y_pred = sub["predicted_price"].to_numpy(dtype=float)
        residuals = y_true - y_pred
        abs_err = np.abs(residuals)
        rows.append(
            {
                "segment_type": group_type,
                "segment_value": str(group_val),
                "count": int(len(sub)),
                "share_pct": round(len(sub) / len(df) * 100.0, 2),
                "mean_actual_inr": round(float(np.mean(y_true)), 2),
                "mean_predicted_inr": round(float(np.mean(y_pred)), 2),
                "mae_inr": round(float(mean_absolute_error(y_true, y_pred)), 2),
                "rmse_inr": round(float(root_mean_squared_error(y_true, y_pred)), 2),
                "median_ae_inr": round(float(np.median(abs_err)), 2),
                "p95_abs_error_inr": round(float(np.percentile(abs_err, 95)), 2),
                "mean_residual_inr": round(float(np.mean(residuals)), 2),
                "r2": round(float(r2_score(y_true, y_pred)), 4) if len(sub) >= 10 and np.std(y_true) > 0 else np.nan,
            }
        )
    return rows


def run_phase5_error_analysis(
    dataset_path: Path = DATASET_PATH,
    breakdown_csv: Path = PHASE5_REPORTS_DIR / "phase5_error_breakdown.csv",
    largest_errors_csv: Path = PHASE5_REPORTS_DIR / "phase5_largest_errors.csv",
    dist_fig_path: Path = PHASE5_FIGURES_DIR / "04_phase5_actual_vs_predicted_residuals.png",
    breakdown_fig_path: Path = PHASE5_FIGURES_DIR / "05_phase5_error_breakdown.png",
) -> dict[str, Any]:
    """Perform descriptive post-freeze error analysis on the 60,031-row test set."""
    pipeline, _ = verify_frozen_phase4_artifact()

    raw_df = load_dataset(dataset_path)
    cleaned_df = clean_raw_dataframe(raw_df, drop_flight=True, require_target=True)
    _, X_test, _, y_test = split_train_test(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify_by="class",
    )

    y_pred = pipeline.predict(X_test)
    analysis_df = X_test.copy()
    analysis_df["actual_price"] = y_test.to_numpy(dtype=float)
    analysis_df["predicted_price"] = np.asarray(y_pred, dtype=float)
    analysis_df["residual"] = analysis_df["actual_price"] - analysis_df["predicted_price"]
    analysis_df["abs_error"] = np.abs(analysis_df["residual"])
    analysis_df["airline_class"] = (
        analysis_df["airline"].astype(str) + "_" + analysis_df["class"].astype(str)
    )
    analysis_df["fare_range"] = pd.cut(
        analysis_df["actual_price"],
        bins=[0, 5000, 15000, 40000, 70000, 200000],
        labels=["< 5,000", "5,000 - 15,000", "15,000 - 40,000", "40,000 - 70,000", "> 70,000"],
    )

    segment_rows: list[dict[str, Any]] = []
    segment_rows.extend(_segment_metrics(analysis_df, "overall", pd.Series("All Test Rows", index=analysis_df.index)))
    segment_rows.extend(_segment_metrics(analysis_df, "class", "class"))
    segment_rows.extend(_segment_metrics(analysis_df, "airline", "airline"))
    segment_rows.extend(_segment_metrics(analysis_df, "airline_class", "airline_class"))
    segment_rows.extend(_segment_metrics(analysis_df, "stops", "stops"))
    segment_rows.extend(_segment_metrics(analysis_df, "fare_range", "fare_range"))

    breakdown_df = pd.DataFrame(segment_rows)
    breakdown_csv.parent.mkdir(parents=True, exist_ok=True)
    breakdown_df.to_csv(breakdown_csv, index=False)

    largest_df = (
        analysis_df.sort_values("abs_error", ascending=False)
        .head(20)[
            [
                "airline",
                "source_city",
                "destination_city",
                "departure_time",
                "arrival_time",
                "stops",
                "class",
                "duration",
                "days_left",
                "actual_price",
                "predicted_price",
                "residual",
                "abs_error",
            ]
        ]
        .round(2)
        .reset_index(drop=True)
    )
    largest_df.to_csv(largest_errors_csv, index=False)

    residual_stats = {
        "mean": round(float(analysis_df["residual"].mean()), 2),
        "std": round(float(analysis_df["residual"].std()), 2),
        "median": round(float(analysis_df["residual"].median()), 2),
        "p05": round(float(np.percentile(analysis_df["residual"], 5)), 2),
        "p95": round(float(np.percentile(analysis_df["residual"], 95)), 2),
        "min": round(float(analysis_df["residual"].min()), 2),
        "max": round(float(analysis_df["residual"].max()), 2),
        "abs_error_p95": round(float(np.percentile(analysis_df["abs_error"], 95)), 2),
        "abs_error_p99": round(float(np.percentile(analysis_df["abs_error"], 99)), 2),
    }

    # Figure 4: Actual vs Predicted Distribution + Residual Distribution
    dist_fig_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5.2))

    sns.kdeplot(analysis_df["actual_price"], label="Actual Price", color="#0284c7", linewidth=2, ax=axes1[0])
    sns.kdeplot(analysis_df["predicted_price"], label="Predicted Price", color="#f59e0b", linestyle="--", linewidth=2, ax=axes1[0])
    axes1[0].set_title("Phase 5: Actual vs. Predicted Fare Density (60,031 Test Rows)")
    axes1[0].set_xlabel("Price (INR)")
    axes1[0].set_ylabel("Density")
    axes1[0].legend()

    clipped_res = analysis_df["residual"].clip(-15000, 15000)
    sns.histplot(clipped_res, bins=60, kde=True, color="#7c3aed", ax=axes1[1])
    axes1[1].axvline(0.0, color="red", linestyle="--", linewidth=1.5)
    axes1[1].set_title("Phase 5: Residual Distribution (Clipped to [-15k, +15k] INR)")
    axes1[1].set_xlabel("Residual = Actual - Predicted (INR)")
    axes1[1].set_ylabel("Flight Count")

    plt.tight_layout()
    fig1.savefig(dist_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # Figure 5: Error Breakdown across Class, Airline, Stops, and Fare Ranges
    breakdown_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 10))
    panels = [
        (axes2[0, 0], "class", "MAE & RMSE by Cabin Class"),
        (axes2[0, 1], "airline", "MAE & RMSE by Airline"),
        (axes2[1, 0], "stops", "MAE & RMSE by Number of Stops"),
        (axes2[1, 1], "fare_range", "MAE & RMSE by Actual Fare-Price Range (INR)"),
    ]
    for ax, seg_type, title in panels:
        sub = breakdown_df[breakdown_df["segment_type"] == seg_type].copy()
        melted = sub.melt(
            id_vars="segment_value",
            value_vars=["mae_inr", "rmse_inr"],
            var_name="metric",
            value_name="inr",
        )
        melted["metric"] = melted["metric"].map({"mae_inr": "MAE", "rmse_inr": "RMSE"})
        sns.barplot(
            data=melted,
            x="segment_value",
            y="inr",
            hue="metric",
            palette=["#0ea5e9", "#0f766e"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Error (INR)")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="")

    plt.tight_layout()
    fig2.savefig(breakdown_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return {
        "breakdown_df": breakdown_df,
        "largest_errors_df": largest_df,
        "residual_stats": residual_stats,
        "breakdown_csv": breakdown_csv,
        "largest_errors_csv": largest_errors_csv,
        "figures": [dist_fig_path, breakdown_fig_path],
    }


if __name__ == "__main__":
    out = run_phase5_error_analysis()
    print("Residual summary:", out["residual_stats"])
    print("\nBreakdown by segment:")
    print(out["breakdown_df"].to_string(index=False))
    print("\nTop 5 largest errors:")
    print(out["largest_errors_df"].head(5).to_string(index=False))
