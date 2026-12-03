"""Explainability and permutation feature-importance analysis from Phase 4 validation outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    CATEGORICAL_NOMINAL_COLUMNS,
    ORDINAL_COLUMNS,
    PHASE4_REPORTS_DIR,
    PHASE5_FIGURES_DIR,
    PHASE5_REPORTS_DIR,
    TUNED_MODEL_PATH,
)

ENGINEERED_FEATURES_PHASE4 = {
    "airline_class",
    "is_nonstop",
    "is_last_minute",
    "days_left_inv",
    "duration_per_stop",
}


def classify_transformed_feature(feature_name: str) -> tuple[str, str, str]:
    """Map a transformed preprocessor column name to (feature_group, feature_origin, encoding_type)."""
    if feature_name in ORDINAL_COLUMNS:
        return feature_name, "original", "ordinal"
    if feature_name in ("duration_minutes", "days_left"):
        return feature_name, "original", "numeric"
    if feature_name in ("is_nonstop", "is_last_minute", "days_left_inv", "duration_per_stop"):
        return feature_name, "engineered", "numeric"
    if feature_name.startswith("airline_class_"):
        return "airline_class", "engineered", "one_hot"

    for col in sorted(CATEGORICAL_NOMINAL_COLUMNS, key=len, reverse=True):
        prefix = f"{col}_"
        if feature_name.startswith(prefix):
            return col, "original", "one_hot"

    return feature_name, "unknown", "unknown"


def analyze_feature_importance(
    importance_csv: Path = PHASE4_REPORTS_DIR / "feature_importance.csv",
    model_path: Path = TUNED_MODEL_PATH,
    output_csv: Path = PHASE5_REPORTS_DIR / "phase5_feature_importance_analysis.csv",
    top15_fig_path: Path = PHASE5_FIGURES_DIR / "01_phase5_feature_importance_top15.png",
    group_fig_path: Path = PHASE5_FIGURES_DIR / "02_phase5_feature_group_importance.png",
) -> dict[str, Any]:
    """Verify validation-set permutation importances against the saved pipeline and generate charts."""
    if not importance_csv.exists():
        raise FileNotFoundError(f"Phase 4 importance CSV not found at '{importance_csv}'.")

    imp_df = pd.read_csv(importance_csv)
    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    expected_names = list(preprocessor.get_feature_names_out())

    if set(imp_df["transformed_feature"]) != set(expected_names):
        raise ValueError(
            "Mismatch between Phase 4 importance feature names and saved preprocessor outputs."
        )

    imp_df = imp_df.sort_values("importance_rmse_increase", ascending=False).reset_index(drop=True)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)

    mapped = imp_df["transformed_feature"].apply(classify_transformed_feature)
    imp_df["feature_group"] = [m[0] for m in mapped]
    imp_df["feature_origin"] = [m[1] for m in mapped]
    imp_df["encoding_type"] = [m[2] for m in mapped]

    total_pos = float(imp_df["importance_rmse_increase"].clip(lower=0.0).sum())
    imp_df["importance_share_pct"] = np.round(
        imp_df["importance_rmse_increase"].clip(lower=0.0) / total_pos * 100.0, 2
    )

    ordered_cols = [
        "rank",
        "transformed_feature",
        "feature_group",
        "feature_origin",
        "encoding_type",
        "importance_rmse_increase",
        "importance_std",
        "importance_share_pct",
    ]
    imp_df = imp_df[ordered_cols]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    imp_df.to_csv(output_csv, index=False)

    group_df = (
        imp_df.groupby(["feature_group", "feature_origin", "encoding_type"], as_index=False)[
            ["importance_rmse_increase", "importance_share_pct"]
        ]
        .sum()
        .sort_values("importance_rmse_increase", ascending=False)
        .reset_index(drop=True)
    )

    # Visualization 1: Top 15 Transformed Features
    top15_fig_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    top15 = imp_df.head(15).iloc[::-1]
    colors = ["#0284c7" if orig == "original" else "#f59e0b" for orig in top15["feature_origin"]]

    fig1, ax1 = plt.subplots(figsize=(11, 6.5))
    ax1.barh(
        top15["transformed_feature"],
        top15["importance_rmse_increase"],
        xerr=top15["importance_std"],
        color=colors,
        alpha=0.92,
    )
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#0284c7", label="Original Dataset Feature"),
        Patch(facecolor="#f59e0b", label="Engineered Feature"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right")
    ax1.set_title("Phase 5: Top 15 Validation Permutation Feature Importances (46 Transformed Features)")
    ax1.set_xlabel("Mean Validation RMSE Increase (INR) When Permuted")
    plt.tight_layout()
    fig1.savefig(top15_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # Visualization 2: Aggregated Feature-Group Importance
    group_plot = group_df.iloc[::-1]
    group_colors = ["#0284c7" if orig == "original" else "#f59e0b" for orig in group_plot["feature_origin"]]
    fig2, ax2 = plt.subplots(figsize=(10.5, 6))
    ax2.barh(group_plot["feature_group"], group_plot["importance_rmse_increase"], color=group_colors, alpha=0.92)
    ax2.legend(handles=legend_handles, loc="lower right")
    ax2.set_title("Phase 5: Summed Permutation RMSE Impact by Feature Group (Validation Set)")
    ax2.set_xlabel("Summed RMSE Increase Across Encoded Columns (INR)")
    plt.tight_layout()
    fig2.savefig(group_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return {
        "feature_importance_df": imp_df,
        "group_importance_df": group_df,
        "output_csv": output_csv,
        "figures": [top15_fig_path, group_fig_path],
    }


if __name__ == "__main__":
    res = analyze_feature_importance()
    print("Top 10 Features:\n", res["feature_importance_df"].head(10).to_string(index=False))
    print("\nGrouped Importance:\n", res["group_importance_df"].to_string(index=False))
