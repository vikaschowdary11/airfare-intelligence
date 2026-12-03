"""Phase 4: Feature engineering ablation, hyperparameter tuning, size trade-offs, and feature importance."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from config import (
    BASE_FEATURE_COLUMNS,
    CATEGORICAL_NOMINAL_COLUMNS,
    CLASS_ORDER,
    DATASET_PATH,
    MODEL_COMPARISON_PATH,
    ORDINAL_COLUMNS,
    PHASE4_FIGURES_DIR,
    PHASE4_REPORTS_DIR,
    RANDOM_STATE,
    STOPS_ORDER,
    TARGET_COLUMN,
    TEST_SIZE,
    TUNED_MODEL_METADATA_PATH,
    TUNED_MODEL_PATH,
)
from src.data_loader import load_dataset
from src.evaluate import compute_regression_metrics
from src.feature_engineering import (
    ALL_ENGINEERED_OPTIONS,
    build_feature_and_preprocessing_steps,
    resolve_feature_columns,
)
from src.preprocessing import (
    clean_raw_dataframe,
    make_price_binned_cv_splits,
    make_price_bins,
    split_train_test,
)

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def build_phase4_pipeline(
    estimator: Any,
    convert_duration_to_minutes: bool = True,
    last_minute_threshold: int = 5,
    enabled_engineered_features: tuple[str, ...] | list[str] | None = None,
) -> Pipeline:
    """Build a complete leak-free Pipeline for Phase 4 experiments."""
    steps = build_feature_and_preprocessing_steps(
        convert_duration_to_minutes=convert_duration_to_minutes,
        last_minute_threshold=last_minute_threshold,
        enabled_engineered_features=enabled_engineered_features,
    )
    steps.append(("regressor", estimator))
    return Pipeline(steps=steps)


def evaluate_feature_engineering(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, tuple[str, ...], int]:
    """Compare base vs engineered features, leave-one-out ablation, and last-minute thresholds on CV."""
    print("\n=== Stage A: Feature Engineering Evaluation (Training-Only 3-Fold CV) ===", flush=True)
    rows: list[dict[str, Any]] = []

    experiments: list[tuple[str, str, tuple[str, ...] | None, int]] = [
        ("Base Features Only", "feature_set", (), 5),
        ("All 6 Engineered (k=5)", "feature_set", ALL_ENGINEERED_OPTIONS, 5),
    ]
    for dropped in ALL_ENGINEERED_OPTIONS:
        kept = tuple(f for f in ALL_ENGINEERED_OPTIONS if f != dropped)
        experiments.append((f"Drop {dropped}", "ablation_loo", kept, 5))

    for threshold in (2, 3, 5, 7, 10, 14):
        experiments.append(
            (f"last_minute_threshold={threshold}", "threshold_test", ALL_ENGINEERED_OPTIONS, threshold)
        )

    probes = {
        "LinearRegression": LinearRegression(),
        "DecisionTree(depth=20,leaf=5)": DecisionTreeRegressor(
            max_depth=20, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
    }

    for probe_name, estimator in probes.items():
        for label, group, enabled, threshold in experiments:
            pipe = build_phase4_pipeline(
                estimator=estimator,
                convert_duration_to_minutes=True,
                last_minute_threshold=threshold,
                enabled_engineered_features=enabled,
            )
            cv_res = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv_splits,
                scoring=SCORING,
                n_jobs=3,
            )
            rmse = float(-np.mean(cv_res["test_rmse"]))
            mae = float(-np.mean(cv_res["test_mae"]))
            r2 = float(np.mean(cv_res["test_r2"]))
            rows.append(
                {
                    "probe_model": probe_name,
                    "experiment_group": group,
                    "experiment": label,
                    "last_minute_threshold": threshold,
                    "n_engineered_features": len(enabled) if enabled is not None else len(ALL_ENGINEERED_OPTIONS),
                    "cv_mae": round(mae, 4),
                    "cv_rmse": round(rmse, 4),
                    "cv_r2": round(r2, 6),
                }
            )
            print(
                f"  [{probe_name}] {label}: CV MAE={mae:,.2f} | CV RMSE={rmse:,.2f} | R2={r2:.6f}",
                flush=True,
            )

    fe_df = pd.DataFrame(rows)
    out_csv = PHASE4_REPORTS_DIR / "feature_engineering_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fe_df.to_csv(out_csv, index=False)

    # Determine retained features from the tree probe (primary nonlinear family)
    tree_df = fe_df[fe_df["probe_model"] == "DecisionTree(depth=20,leaf=5)"]
    full_rmse = float(tree_df.loc[tree_df["experiment"] == "All 6 Engineered (k=5)", "cv_rmse"].iloc[0])

    retained: list[str] = []
    for feat in ALL_ENGINEERED_OPTIONS:
        drop_rmse = float(tree_df.loc[tree_df["experiment"] == f"Drop {feat}", "cv_rmse"].iloc[0])
        # Retain feature if dropping it worsens (increases) RMSE or is within noise (< 1 INR)
        if drop_rmse >= full_rmse - 1.0:
            retained.append(feat)
    if not retained:
        retained = list(ALL_ENGINEERED_OPTIONS)

    thresh_df = tree_df[tree_df["experiment_group"] == "threshold_test"].sort_values("cv_rmse")
    best_threshold = int(thresh_df.iloc[0]["last_minute_threshold"])
    print(f"Retained engineered features: {retained} | Selected threshold: {best_threshold}", flush=True)
    return fe_df, tuple(retained), best_threshold


def tune_models_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    enabled_features: tuple[str, ...],
    last_minute_threshold: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Tune DecisionTree, RandomForest, and GradientBoosting on training-only CV."""
    print("\n=== Stage B: Hyperparameter Tuning (Training-Only 3-Fold CV) ===", flush=True)
    search_rows: list[dict[str, Any]] = []
    best_configs: dict[str, dict[str, Any]] = {}

    # Baseline LinearRegression on the exact same CV splits
    lr_pipe = build_phase4_pipeline(
        LinearRegression(),
        convert_duration_to_minutes=True,
        last_minute_threshold=last_minute_threshold,
        enabled_engineered_features=enabled_features,
    )
    lr_cv = cross_validate(lr_pipe, X_train, y_train, cv=cv_splits, scoring=SCORING, n_jobs=3)
    lr_summary = {
        "model": "Linear Regression",
        "rank_within_model": 1,
        "params": "{}",
        "cv_mae": round(float(-np.mean(lr_cv["test_mae"])), 4),
        "cv_rmse": round(float(-np.mean(lr_cv["test_rmse"])), 4),
        "cv_r2": round(float(np.mean(lr_cv["test_r2"])), 6),
        "mean_fit_time_sec": round(float(np.mean(lr_cv["fit_time"])), 2),
    }
    search_rows.append(lr_summary)
    best_configs["Linear Regression"] = {
        "estimator": LinearRegression(),
        "params": {},
        "cv_mae": lr_summary["cv_mae"],
        "cv_rmse": lr_summary["cv_rmse"],
        "cv_r2": lr_summary["cv_r2"],
    }
    print(
        f"  Linear Regression CV: MAE={lr_summary['cv_mae']:,.2f} | "
        f"RMSE={lr_summary['cv_rmse']:,.2f} | R2={lr_summary['cv_r2']:.6f}",
        flush=True,
    )

    search_specs = [
        (
            "Decision Tree",
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                "regressor__max_depth": [12, 16, 20, 25, 30, None],
                "regressor__min_samples_split": [2, 5, 10, 20, 40],
                "regressor__min_samples_leaf": [1, 2, 5, 10, 20],
                "regressor__max_features": [None, 0.7, 0.85, "sqrt"],
            },
            12,
            4,
        ),
        (
            "Random Forest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "regressor__n_estimators": [40, 60, 80, 100],
                "regressor__max_depth": [20, 24, 28, None],
                "regressor__min_samples_split": [2, 5, 10],
                "regressor__min_samples_leaf": [2, 4, 8],
                "regressor__max_features": [0.6, 0.8, 1.0],
                "regressor__max_samples": [0.6, 0.75, 0.9, None],
            },
            5,
            1,  # estimator uses n_jobs=-1 to avoid duplicating 240k arrays across processes
        ),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__n_estimators": [100, 150],
                "regressor__learning_rate": [0.05, 0.1, 0.15],
                "regressor__max_depth": [3, 4, 5],
                "regressor__min_samples_leaf": [5, 10, 20],
                "regressor__subsample": [0.7, 0.85, 1.0],
            },
            6,
            4,
        ),
    ]

    for model_name, base_estimator, param_dist, n_iter, cv_jobs in search_specs:
        print(f"Running RandomizedSearchCV for {model_name} (n_iter={n_iter})...", flush=True)
        pipe = build_phase4_pipeline(
            estimator=base_estimator,
            convert_duration_to_minutes=True,
            last_minute_threshold=last_minute_threshold,
            enabled_engineered_features=enabled_features,
        )
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring=SCORING,
            refit=False,
            cv=cv_splits,
            random_state=RANDOM_STATE,
            n_jobs=cv_jobs,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        cv_res = pd.DataFrame(search.cv_results_)
        cv_res["cv_rmse"] = -cv_res["mean_test_rmse"]
        cv_res["cv_mae"] = -cv_res["mean_test_mae"]
        cv_res["cv_r2"] = cv_res["mean_test_r2"]
        cv_res = cv_res.sort_values("cv_rmse", ascending=True).reset_index(drop=True)

        for idx, row in cv_res.iterrows():
            clean_params = {
                k.replace("regressor__", ""): v for k, v in row["params"].items()
            }
            search_rows.append(
                {
                    "model": model_name,
                    "rank_within_model": int(idx + 1),
                    "params": json.dumps(clean_params, sort_keys=True),
                    "cv_mae": round(float(row["cv_mae"]), 4),
                    "cv_rmse": round(float(row["cv_rmse"]), 4),
                    "cv_r2": round(float(row["cv_r2"]), 6),
                    "mean_fit_time_sec": round(float(row["mean_fit_time"]), 2),
                }
            )

        best_row = cv_res.iloc[0]
        best_params = {
            k.replace("regressor__", ""): v for k, v in best_row["params"].items()
        }
        tuned_estimator = base_estimator.__class__(**{**base_estimator.get_params(), **best_params})
        best_configs[model_name] = {
            "estimator": tuned_estimator,
            "params": best_params,
            "cv_mae": round(float(best_row["cv_mae"]), 4),
            "cv_rmse": round(float(best_row["cv_rmse"]), 4),
            "cv_r2": round(float(best_row["cv_r2"]), 6),
        }
        print(
            f"  Best {model_name}: CV MAE={best_row['cv_mae']:,.2f} | "
            f"CV RMSE={best_row['cv_rmse']:,.2f} | R2={best_row['cv_r2']:.6f} | params={best_params}",
            flush=True,
        )

    search_df = pd.DataFrame(search_rows)
    out_csv = PHASE4_REPORTS_DIR / "hyperparameter_search_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    search_df.to_csv(out_csv, index=False)
    return search_df, best_configs


def evaluate_model_size_tradeoffs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_configs: dict[str, dict[str, Any]],
    enabled_features: tuple[str, ...],
    last_minute_threshold: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measure compressed Joblib size, inference latency, and validation accuracy across RF & tuned models."""
    print("\n=== Stage C: Model Size & Speed Trade-off Study (Validation Split of X_train) ===", flush=True)
    bins = make_price_bins(y_train, n_bins=10)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx, val_idx = next(splitter.split(X_train, bins))
    X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

    rf_best_params = best_configs["Random Forest"]["params"]
    candidates: list[tuple[str, Any, int]] = [
        (
            "RF_Phase3_Ref (100 trees, depth=None, leaf=2)",
            RandomForestRegressor(
                n_estimators=100, max_depth=None, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
            ),
            3,
        ),
        (
            "RF_CV_Best (compress=3)",
            RandomForestRegressor(**{**best_configs["Random Forest"]["estimator"].get_params()}),
            3,
        ),
        (
            "RF_Reduced_Trees_50 (depth=None, leaf=2)",
            RandomForestRegressor(
                n_estimators=50, max_depth=None, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
            ),
            3,
        ),
        (
            "RF_Depth_22 (60 trees, leaf=2)",
            RandomForestRegressor(
                n_estimators=60, max_depth=22, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
            ),
            3,
        ),
        (
            "RF_Leaf_4_Sub_0.75 (60 trees, depth=24)",
            RandomForestRegressor(
                n_estimators=60,
                max_depth=24,
                min_samples_leaf=4,
                max_samples=0.75,
                max_features=rf_best_params.get("max_features", 1.0),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            3,
        ),
        (
            "RF_Leaf_8_Sub_0.65 (50 trees, depth=20)",
            RandomForestRegressor(
                n_estimators=50,
                max_depth=20,
                min_samples_leaf=8,
                max_samples=0.65,
                max_features=rf_best_params.get("max_features", 1.0),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            3,
        ),
        (
            "RF_CV_Best (compress=6)",
            RandomForestRegressor(**{**best_configs["Random Forest"]["estimator"].get_params()}),
            6,
        ),
        (
            "DecisionTree_CV_Best",
            DecisionTreeRegressor(**{**best_configs["Decision Tree"]["estimator"].get_params()}),
            3,
        ),
        (
            "GradientBoosting_CV_Best",
            GradientBoostingRegressor(**{**best_configs["Gradient Boosting"]["estimator"].get_params()}),
            3,
        ),
    ]

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, (label, est, compress_level) in enumerate(candidates):
            pipe = build_phase4_pipeline(
                estimator=est,
                convert_duration_to_minutes=True,
                last_minute_threshold=last_minute_threshold,
                enabled_engineered_features=enabled_features,
            )
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_val_pred = pipe.predict(X_val)
            pred_ms = (time.perf_counter() - t1) * 1000.0
            metrics = compute_regression_metrics(y_val, y_val_pred)

            artifact_path = tmp_root / f"candidate_{idx}.joblib"
            joblib.dump(pipe, artifact_path, compress=compress_level)
            size_mb = artifact_path.stat().st_size / (1024 * 1024)

            rows.append(
                {
                    "candidate": label,
                    "estimator_class": type(est).__name__,
                    "compress_level": compress_level,
                    "size_mb": round(size_mb, 2),
                    "val_mae": round(metrics["mae"], 4),
                    "val_rmse": round(metrics["rmse"], 4),
                    "val_r2": round(metrics["r2"], 6),
                    "fit_time_sec": round(fit_sec, 2),
                    "val_predict_ms_total": round(pred_ms, 2),
                    "val_predict_ms_per_1k": round(pred_ms / (len(X_val) / 1000.0), 2),
                    "_estimator": est,
                }
            )
            print(
                f"  {label}: size={size_mb:.2f} MB | val RMSE={metrics['rmse']:,.2f} | "
                f"val MAE={metrics['mae']:,.2f} | pred={pred_ms:.1f} ms",
                flush=True,
            )

    tradeoff_df = pd.DataFrame(rows)
    # Select final candidate: within 2% of best validation RMSE, prefer smallest size; fallback to lowest RMSE
    min_rmse = float(tradeoff_df["val_rmse"].min())
    near_optimal = tradeoff_df[tradeoff_df["val_rmse"] <= min_rmse * 1.02].sort_values(
        by=["size_mb", "val_rmse"]
    )
    chosen_row = near_optimal.iloc[0]

    export_df = tradeoff_df.drop(columns=["_estimator"])
    out_csv = PHASE4_REPORTS_DIR / "model_size_tradeoff.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(out_csv, index=False)

    chosen = {
        "label": str(chosen_row["candidate"]),
        "estimator": chosen_row["_estimator"],
        "compress_level": int(chosen_row["compress_level"]),
        "val_rmse": float(chosen_row["val_rmse"]),
        "size_mb": float(chosen_row["size_mb"]),
    }
    print(f"Selected final Phase 4 configuration: {chosen['label']} ({chosen['size_mb']} MB)", flush=True)
    return export_df, chosen


def compute_validation_permutation_importance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    estimator: Any,
    enabled_features: tuple[str, ...],
    last_minute_threshold: int,
) -> pd.DataFrame:
    """Compute permutation importance on a validation split of X_train using transformed feature names."""
    print("\n=== Stage D1: Permutation Feature Importance (Validation Split of X_train) ===", flush=True)
    bins = make_price_bins(y_train, n_bins=10)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx, val_idx = next(splitter.split(X_train, bins))
    X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

    pipe = build_phase4_pipeline(
        estimator=estimator.__class__(**estimator.get_params()),
        convert_duration_to_minutes=True,
        last_minute_threshold=last_minute_threshold,
        enabled_engineered_features=enabled_features,
    )
    pipe.fit(X_tr, y_tr)

    # Transform validation split once so permutation importance maps directly to preprocessor output names
    fe_step = pipe.named_steps["feature_engineering"]
    prep_step = pipe.named_steps["preprocessor"]
    reg_step = pipe.named_steps["regressor"]

    X_val_transformed = prep_step.transform(fe_step.transform(X_val))
    feature_names = prep_step.get_feature_names_out()

    perm = permutation_importance(
        reg_step,
        X_val_transformed,
        y_val,
        n_repeats=5,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    imp_df = pd.DataFrame(
        {
            "transformed_feature": feature_names,
            "importance_rmse_increase": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_rmse_increase", ascending=False).reset_index(drop=True)

    out_csv = PHASE4_REPORTS_DIR / "feature_importance.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    imp_df.to_csv(out_csv, index=False)
    print("Top 10 transformed features by RMSE increase on permutation:")
    print(imp_df.head(10).to_string(index=False), flush=True)
    return imp_df


def generate_phase4_plots(
    fe_df: pd.DataFrame,
    tradeoff_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    best_predictions: np.ndarray,
    y_test: pd.Series,
    best_label: str,
) -> list[Path]:
    """Create all Phase 4 visualizations inside reports/figures/phase4/."""
    PHASE4_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[Path] = []

    # 1. Baseline vs Tuned Comparison
    p1 = PHASE4_FIGURES_DIR / "09_baseline_vs_tuned_comparison.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    palette = sns.color_palette("mako", n_colors=len(comparison_df))
    for ax, col, title, fmt in [
        (axes[0], "test_mae", "Test MAE (INR) - Lower is Better", "{:,.0f}"),
        (axes[1], "test_rmse", "Test RMSE (INR) - Lower is Better", "{:,.0f}"),
        (axes[2], "test_r2", "Test R² - Higher is Better", "{:.4f}"),
    ]:
        bars = ax.bar(comparison_df["label"], comparison_df[col], color=palette)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
        for bar, val in zip(bars, comparison_df[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    if comparison_df["test_r2"].min() > 0.5:
        axes[2].set_ylim(max(0.0, comparison_df["test_r2"].min() - 0.04), 1.02)
    plt.tight_layout()
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Final Tuned Model Actual vs Predicted & Residuals
    p2 = PHASE4_FIGURES_DIR / "10_tuned_actual_vs_predicted_and_residuals.png"
    y_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = np.asarray(best_predictions, dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_arr), size=min(12000, len(y_arr)), replace=False)
    metrics = compute_regression_metrics(y_arr, y_pred_arr)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_arr[idx], y_pred_arr[idx], alpha=0.25, s=12, color="#0284c7")
    axes[0].plot([y_arr.min(), y_arr.max()], [y_arr.min(), y_arr.max()], "r--", lw=1.5)
    axes[0].set_title(f"{best_label}\nActual vs Predicted (R²={metrics['r2']:.4f}, RMSE={metrics['rmse']:,.0f})")
    axes[0].set_xlabel("Actual Price (INR)")
    axes[0].set_ylabel("Predicted Price (INR)")

    residuals = y_arr - y_pred_arr
    axes[1].scatter(y_pred_arr[idx], residuals[idx], alpha=0.25, s=12, color="#7c3aed")
    axes[1].axhline(0.0, color="red", linestyle="--", lw=1.5)
    axes[1].set_title(f"{best_label}\nResiduals (MAE={metrics['mae']:,.0f})")
    axes[1].set_xlabel("Predicted Price (INR)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Feature Engineering Ablation & Thresholds
    p3 = PHASE4_FIGURES_DIR / "11_feature_engineering_ablation.png"
    tree_fe = fe_df[fe_df["probe_model"] == "DecisionTree(depth=20,leaf=5)"]
    abl = tree_fe[tree_fe["experiment_group"].isin(["feature_set", "ablation_loo"])].copy()
    thr = tree_fe[tree_fe["experiment_group"] == "threshold_test"].sort_values("last_minute_threshold")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=abl, y="experiment", x="cv_rmse", hue="experiment", palette="crest", legend=False, ax=axes[0])
    axes[0].set_title("Feature Engineering LOO Ablation (3-Fold CV RMSE)")
    axes[0].set_xlabel("CV RMSE (INR) - Lower is Better")
    axes[0].set_ylabel("")

    axes[1].plot(thr["last_minute_threshold"], thr["cv_rmse"], marker="o", linewidth=2, color="#0f766e")
    axes[1].set_title("is_last_minute Threshold Sensitivity (3-Fold CV RMSE)")
    axes[1].set_xlabel("days_left <= threshold")
    axes[1].set_ylabel("CV RMSE (INR)")
    plt.tight_layout()
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    # 4. Model Size vs RMSE Trade-off
    p4 = PHASE4_FIGURES_DIR / "12_model_size_vs_rmse_tradeoff.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=tradeoff_df,
        x="size_mb",
        y="val_rmse",
        hue="estimator_class",
        s=140,
        ax=ax,
    )
    for _, row in tradeoff_df.iterrows():
        ax.annotate(
            row["candidate"].split(" (")[0],
            (row["size_mb"], row["val_rmse"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_title("Model Artifact Size (MB) vs Validation RMSE (INR)")
    ax.set_xlabel("Compressed Joblib Size (MB)")
    ax.set_ylabel("Validation RMSE (INR)")
    plt.tight_layout()
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p4)

    # 5. Permutation Feature Importance (Top 15)
    p5 = PHASE4_FIGURES_DIR / "13_permutation_feature_importance.png"
    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        top15["transformed_feature"],
        top15["importance_rmse_increase"],
        xerr=top15["importance_std"],
        color="#2563eb",
        alpha=0.9,
    )
    ax.set_title(f"Top 15 Permutation Feature Importances ({best_label})")
    ax.set_xlabel("Mean RMSE Increase (INR) When Feature Permuted")
    plt.tight_layout()
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(p5)

    return generated


def run_phase4_pipeline(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Execute complete Phase 4 workflow without altering Phase 3 artifacts."""
    raw_df = load_dataset(dataset_path)
    cleaned_df = clean_raw_dataframe(raw_df, drop_flight=True, require_target=True)
    # Keep exact outer split from Phase 3 so held-out comparison is apples-to-apples
    X_train, X_test, y_train, y_test = split_train_test(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify_by="class",
    )

    cv_splits = make_price_binned_cv_splits(
        X_train, y_train, n_splits=3, n_bins=10, random_state=RANDOM_STATE
    )

    # Stage A: Feature engineering ablation & threshold evaluation (training CV only)
    fe_df, retained_features, best_threshold = evaluate_feature_engineering(
        X_train, y_train, cv_splits
    )

    # Stage B: Hyperparameter tuning (training CV only)
    search_df, best_configs = tune_models_cv(
        X_train, y_train, cv_splits, retained_features, best_threshold
    )

    # Stage C: Model size & latency trade-off study (validation split of X_train only)
    tradeoff_df, chosen = evaluate_model_size_tradeoffs(
        X_train, y_train, best_configs, retained_features, best_threshold
    )

    # Stage D1: Validation-set permutation feature importance (X_train validation split only)
    imp_df = compute_validation_permutation_importance(
        X_train, y_train, chosen["estimator"], retained_features, best_threshold
    )

    # Stage D2: Refit tuned models & selected final configuration on full X_train, evaluate once on held-out X_test
    print("\n=== Stage D2: Full Train Refit & Single Held-Out Test Evaluation ===", flush=True)
    phase3_baseline_df = pd.read_csv(MODEL_COMPARISON_PATH)
    comparison_rows: list[dict[str, Any]] = []
    for _, row in phase3_baseline_df.iterrows():
        comparison_rows.append(
            {
                "phase": "Phase 3 Baseline",
                "label": f"P3 {row['model']}",
                "model": row["model"],
                "test_mae": float(row["mae"]),
                "test_rmse": float(row["rmse"]),
                "test_r2": float(row["r2"]),
                "train_time_sec": float(row["train_time_sec"]),
                "predict_ms_total": np.nan,
            }
        )

    final_pipeline: Pipeline | None = None
    final_test_preds: np.ndarray | None = None
    final_metrics: dict[str, float] = {}
    final_train_sec = 0.0
    final_pred_ms = 0.0

    raw_family = type(chosen["estimator"]).__name__.replace("Regressor", "")
    selected_family = {
        "RandomForest": "Random Forest",
        "DecisionTree": "Decision Tree",
        "GradientBoosting": "Gradient Boosting",
    }.get(raw_family, raw_family)
    eval_models: list[tuple[str, str, Any]] = [
        ("P4 Linear Regression", "Linear Regression", best_configs["Linear Regression"]["estimator"]),
        ("P4 Tuned Decision Tree", "Decision Tree", best_configs["Decision Tree"]["estimator"]),
        ("P4 Tuned Gradient Boosting", "Gradient Boosting", best_configs["Gradient Boosting"]["estimator"]),
        ("P4 Tuned Selected", selected_family, chosen["estimator"]),
    ]
    # Also include CV-best unconstrained RF if chosen differs from it
    if not chosen["label"].startswith("RF_CV_Best"):
        eval_models.append(
            ("P4 CV-Best RF", "Random Forest", best_configs["Random Forest"]["estimator"])
        )

    for label, family_name, est in eval_models:
        pipe = build_phase4_pipeline(
            estimator=est.__class__(**est.get_params()),
            convert_duration_to_minutes=True,
            last_minute_threshold=best_threshold,
            enabled_engineered_features=retained_features,
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = pipe.predict(X_test)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        metrics = compute_regression_metrics(y_test, preds)

        comparison_rows.append(
            {
                "phase": "Phase 4 Tuned",
                "label": label,
                "model": family_name,
                "test_mae": round(metrics["mae"], 4),
                "test_rmse": round(metrics["rmse"], 4),
                "test_r2": round(metrics["r2"], 6),
                "train_time_sec": round(fit_sec, 2),
                "predict_ms_total": round(pred_ms, 2),
            }
        )
        print(
            f"  {label}: Test MAE={metrics['mae']:,.2f} | Test RMSE={metrics['rmse']:,.2f} | "
            f"Test R2={metrics['r2']:.6f} (fit={fit_sec:.2f}s, pred={pred_ms:.1f}ms)",
            flush=True,
        )
        if label == "P4 Tuned Selected":
            final_pipeline = pipe
            final_test_preds = preds
            final_metrics = metrics
            final_train_sec = fit_sec
            final_pred_ms = pred_ms

    comparison_df = pd.DataFrame(comparison_rows).sort_values("test_rmse").reset_index(drop=True)
    comp_csv = PHASE4_REPORTS_DIR / "baseline_vs_tuned_comparison.csv"
    comp_csv.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comp_csv, index=False)

    assert final_pipeline is not None and final_test_preds is not None

    # Save tuned Joblib pipeline & metadata (separate from Phase 3 artifacts)
    TUNED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, TUNED_MODEL_PATH, compress=chosen["compress_level"])
    saved_size_mb = round(TUNED_MODEL_PATH.stat().st_size / (1024 * 1024), 2)

    nominal, ordinal, numeric = resolve_feature_columns(
        convert_duration_to_minutes=True,
        enabled_engineered_features=retained_features,
    )
    preprocessor = final_pipeline.named_steps["preprocessor"]
    regressor = final_pipeline.named_steps["regressor"]

    categorical_options = {
        col: sorted(X_train[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_NOMINAL_COLUMNS
    }
    categorical_options["stops"] = list(STOPS_ORDER)
    categorical_options["class"] = list(CLASS_ORDER)

    metadata = {
        "phase": "Phase 4 - Tuned & Size-Optimized Pipeline",
        "selected_configuration": chosen["label"],
        "estimator_class": type(regressor).__name__,
        "estimator_params": regressor.get_params(),
        "compress_level": chosen["compress_level"],
        "saved_size_mb": saved_size_mb,
        "cv_strategy": "3-fold StratifiedKFold on 10 fare-price quantile bins (training data only)",
        "primary_cv_metric": "neg_root_mean_squared_error",
        "test_set_disclosure": (
            "Held-out test set (60,031 rows) was previously evaluated in Phase 3; "
            "kept untouched during all Phase 4 tuning/ablation and evaluated once at the end."
        ),
        "test_metrics": {
            "mae": round(final_metrics["mae"], 4),
            "rmse": round(final_metrics["rmse"], 4),
            "r2": round(final_metrics["r2"], 6),
            "train_time_sec": round(final_train_sec, 2),
            "test_predict_ms_total": round(final_pred_ms, 2),
        },
        "feature_engineering": {
            "convert_duration_to_minutes": True,
            "last_minute_threshold": best_threshold,
            "retained_engineered_features": list(retained_features),
            "nominal_features": nominal,
            "ordinal_features": ordinal,
            "numeric_features": numeric,
            "ordinal_orders": {"stops": list(STOPS_ORDER), "class": list(CLASS_ORDER)},
            "transformed_feature_count": int(len(preprocessor.get_feature_names_out())),
            "transformed_feature_names": preprocessor.get_feature_names_out().tolist(),
        },
        "input_schema": {
            "base_features": list(BASE_FEATURE_COLUMNS),
            "target_column": TARGET_COLUMN,
            "categorical_options": categorical_options,
            "numeric_ranges_hours": {
                "duration": {"min": float(X_train["duration"].min()), "max": float(X_train["duration"].max())},
                "days_left": {"min": int(X_train["days_left"].min()), "max": int(X_train["days_left"].max())},
            },
        },
    }
    with TUNED_MODEL_METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    figures = generate_phase4_plots(
        fe_df=fe_df,
        tradeoff_df=tradeoff_df,
        imp_df=imp_df,
        comparison_df=comparison_df,
        best_predictions=final_test_preds,
        y_test=y_test,
        best_label=chosen["label"],
    )

    return {
        "fe_df": fe_df,
        "search_df": search_df,
        "tradeoff_df": tradeoff_df,
        "imp_df": imp_df,
        "comparison_df": comparison_df,
        "chosen": chosen,
        "saved_size_mb": saved_size_mb,
        "figures": figures,
    }


if __name__ == "__main__":
    run_phase4_pipeline()
