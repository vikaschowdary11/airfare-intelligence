# Phase 5 Report: Final Model Evaluation, Explainability & Deployment Preparation

## 1. Frozen Phase 4 Model Selection
The frozen Phase 4 pipeline serialized at `models/tuned_best_model.joblib` (`63,317,443` bytes / `60.38 MiB`, `compress=6`) and documented in `models/tuned_model_metadata.json` uses the exact approved configuration:

- **Pipeline Structure:** `feature_engineering` (`AirfareFeatureEngineer`) → `preprocessor` (`ColumnTransformer`) → `regressor` (`RandomForestRegressor`)
- **Regressor Hyperparameters:**
  - `n_estimators = 80`
  - `max_depth = 28`
  - `min_samples_split = 10`
  - `min_samples_leaf = 2`
  - `max_features = 0.8`
  - `random_state = 42`
- **Feature Engineering Configuration:**
  - `convert_duration_to_minutes = True` (`duration` hours converted to `duration_minutes = round(duration * 60, 2)`)
  - `last_minute_threshold = 7` days (`is_last_minute = int(days_left <= 7)`)
  - **Retained Engineered Features (5):** `airline_class`, `is_nonstop`, `is_last_minute`, `days_left_inv`, `duration_per_stop`
  - **Transformed Feature Count:** `46` features (`6` numeric + `2` ordinal + `38` one-hot nominal)

---

## 2. Final Held-Out Test-Set Evaluation & Baseline Comparison
Evaluated on all **`60,031`** untouched held-out test rows (`20%` stratified split; no test rows were used for feature selection, tuning, or importance calculation). Source: `reports/phase5/phase5_final_model_comparison.csv` & `reports/figures/phase5/03_phase5_model_comparison.png`.

| Model | Test MAE (INR) | Test RMSE (INR) | Test R² | Train Time | Test Pred (`60,031` rows) | Artifact Size |
|---|---:|---:|---:|---:|---:|---|
| **Phase 4 Tuned Random Forest (Frozen)** | `1,124.96` | **`2,649.36`** | **`0.986404`** | `30.83s` | `405.63 ms` (`6.757 ms/1k`) | **`60.38 MiB`** (`63,317,443` B) |
| Phase 3 Baseline Random Forest | **`1,090.81`** | `2,683.93` | `0.986047` | `87.58s` | — | `136.42 MiB` (`143,050,830` B) |
| Phase 4 Tuned Decision Tree | `1,311.26` | `2,955.58` | `0.983079` | `4.86s` | `455.73 ms` (`7.592 ms/1k`) | — |
| Phase 3 Baseline Decision Tree | `1,169.76` | `3,511.50` | `0.976115` | `10.71s` | — | — |

- **Key Takeaways:**
  - Relative to the Phase 3 Baseline Random Forest, the frozen Phase 4 model reduces test RMSE by **`₹34.57`**, raises R² to **`0.986404`**, cuts training time by **2.84×**, and reduces compressed artifact size by **55.7%**.
  - Test MAE rose slightly by `+₹34.15` (`₹1,090.81 → ₹1,124.96`) because `min_samples_split=10`, `max_depth=28`, and `max_features=0.8` regularize leaf splits on dense Economy fares while optimizing squared tail errors (`RMSE`).

---

## 3. Model Explainability (Validation-Set Permutation Importance)
Explainability uses the Phase 4 validation-split permutation importance (`48,025` rows, `n_repeats=5`, `scoring="neg_root_mean_squared_error"`), without touching the held-out test set. All `46` transformed names were verified 1:1 against `preprocessor.get_feature_names_out()` (`reports/phase5/phase5_feature_importance_analysis.csv`).

### Top 15 Transformed Features
| Rank | Transformed Feature | Group | Origin | Encoding | RMSE Increase (INR) | Share (%) |
|---:|---|---|---|---|---:|---:|
| 1 | `class` | `class` | original | ordinal | `24,843.28 ± 39.92` | `57.46%` |
| 2 | `duration_minutes` | `duration_minutes` | original | numeric | `3,985.99 ± 35.70` | `9.22%` |
| 3 | `duration_per_stop` | `duration_per_stop` | engineered | numeric | `1,354.70 ± 16.13` | `3.13%` |
| 4 | `airline_class_Vistara_Business` | `airline_class` | engineered | one_hot | `1,311.93 ± 9.40` | `3.03%` |
| 5 | `destination_city_Mumbai` | `destination_city` | original | one_hot | `1,138.57 ± 16.14` | `2.63%` |
| 6 | `source_city_Delhi` | `source_city` | original | one_hot | `978.66 ± 12.94` | `2.26%` |
| 7 | `source_city_Mumbai` | `source_city` | original | one_hot | `892.73 ± 15.35` | `2.06%` |
| 8 | `destination_city_Delhi` | `destination_city` | original | one_hot | `797.25 ± 24.87` | `1.84%` |
| 9 | `source_city_Kolkata` | `source_city` | original | one_hot | `771.48 ± 15.41` | `1.78%` |
| 10 | `destination_city_Kolkata` | `destination_city` | original | one_hot | `737.85 ± 11.99` | `1.71%` |
| 11 | `days_left_inv` | `days_left_inv` | engineered | numeric | `626.18 ± 4.41` | `1.45%` |
| 12 | `days_left` | `days_left` | original | numeric | `623.52 ± 5.21` | `1.44%` |
| 13 | `airline_Vistara` | `airline` | original | one_hot | `442.52 ± 10.36` | `1.02%` |
| 14 | `stops` | `stops` | original | ordinal | `429.26 ± 14.08` | `0.99%` |
| 15 | `destination_city_Hyderabad` | `destination_city` | original | one_hot | `358.76 ± 3.03` | `0.83%` |

- **Original vs. Engineered Drivers:** Cabin `class` (`57.46%` share) and `duration_minutes` (`9.22%`) dominate fare variation, followed by origin/destination hub indicators (`destination_city`, `source_city`) and booking window (`days_left`). Among engineered features, `duration_per_stop` (`3.13%`), `airline_class_Vistara_Business` (`3.03%`), and `days_left_inv` (`1.45%`) capture per-leg flight length, Vistara's Business pricing premium, and nonlinear last-minute booking urgency.
- **Ordinal Encoding Interpretation Caveat:** `class` (`Economy -> 0, Business -> 1`) and `stops` (`zero -> 0, one -> 1, two_or_more -> 2`) use `OrdinalEncoder` purely to preserve category ordering for tree thresholds. Their numeric codes must **not** be interpreted as equal-interval physical distances (e.g., `two_or_more` encompasses 2+ connections and does not imply an identical fare jump from `one` as `zero` to `one`).

---

## 4. Prediction Scenario Testing
Executed 12 realistic raw 9-column itineraries (`S01`–`S12`) plus 6 invalid-payload rejection checks through `src/predict.py` (`reports/phase5/phase5_prediction_scenarios.csv`):
- **All 12 valid scenarios** returned finite, positive INR predictions (`₹1,740.93` for early-bird Economy `AirAsia Bangalore -> Hyderabad`, up to `₹61,240.18` for long-haul Business `Vistara Kolkata -> Chennai`) with automatic `duration_minutes = duration * 60` conversion and zero manual feature transformation.
- **Booking-window directional sanity:** Holding itinerary constant (`Indigo Delhi -> Mumbai`, `2.17` hrs, nonstop Economy), `days_left = 15` predicted `₹3,103.38` vs. `days_left = 2` (`is_last_minute = 1`) predicted `₹6,649.12`. For `Vistara Delhi -> Mumbai` Business (`2.25` hrs), `days_left = 40` predicted `₹36,794.62` vs. `days_left = 1` predicted `₹40,039.77`. *(No ground-truth reference fares are fabricated for hypothetical queries.)*
- **Invalid-input validation (`6/6` rejected cleanly):** Missing column, identical `source_city`/`destination_city`, unknown airline, negative duration, `days_left < 1`, and null `stops` all raised explicit `ValueError` messages.

---

## 5. Descriptive Robustness & Error Analysis (Post-Freeze)
Descriptive breakdown across all `60,031` test rows (`reports/phase5/phase5_error_breakdown.csv`, `reports/phase5/phase5_largest_errors.csv`, `reports/figures/phase5/04_phase5_actual_vs_predicted_residuals.png`, `reports/figures/phase5/05_phase5_error_breakdown.png`):
- **Residual Distribution:** `mean = -₹3.91`, `median = -₹58.08`, `std = ₹2,649.38`, `P5 = -₹2,738.74`, `P95 = +₹3,562.63`, `Median Abs Error = ₹285.22`, `P95 Abs Error = ₹5,455.18`, `P99 Abs Error = ₹12,094.34`.
- **By Cabin Class:**
  - `Economy` (`41,333` rows, `68.85%`): `MAE = ₹672.14`, `RMSE = ₹1,422.47`, `Median AE = ₹244.36`.
  - `Business` (`18,698` rows, `31.15%`): `MAE = ₹2,125.94`, `RMSE = ₹4,249.99`, `Median AE = ₹508.21`.
- **By Airline & Cabin:** `GO_FIRST` (`MAE ₹513.51`), `Vistara_Economy` (`MAE ₹565.00`), `AirAsia` (`MAE ₹682.16`), `SpiceJet` (`MAE ₹763.98`), `Air_India_Economy` (`MAE ₹771.45`), `Indigo` (`MAE ₹791.94`), and `Air_India_Business` (`MAE ₹856.23`, `Median AE ₹73.47`, `R² = 0.9472`) are tightly modeled. **`Vistara_Business`** (`12,117` rows, `MAE ₹2,815.55`, `RMSE ₹4,963.59`) accounts for the largest share of squared error.
- **By Stops:** `zero` (`MAE ₹529.38`, `RMSE ₹1,777.08`), `two_or_more` (`MAE ₹1,059.83`, `RMSE ₹2,276.49`), `one` (`MAE ₹1,215.19`, `RMSE ₹2,770.87`).
- **By Actual Fare Range:** `< ₹5,000` (`MAE ₹330.68`), `₹5,000–₹15,000` (`MAE ₹709.94`), `₹15,000–₹40,000` (`MAE ₹2,082.06`), `₹40,000–₹70,000` (`MAE ₹1,772.70`), and `> ₹70,000` (`1,267` rows, `2.11%`: `MAE ₹8,237.39`, `RMSE ₹10,750.19`, `mean residual = +₹7,237.60`).
- **Root Causes of Large Errors (up to `₹47,277.54`):** High-fare Business listings (`₹80k–₹123k`) reflect dynamic airline fare-bucket jumps, seasonal demand, and specific flight schedules (`flight` code and exact calendar dates are absent from `Clean_Dataset.csv` / excluded from features), causing tree leaf averaging to pull extreme outliers toward regional Business means (`~₹55k–₹71k`).

---

## 6. Deployment Readiness (`src/predict.py`)
`src/predict.py` provides a production-ready inference interface for Phase 6 FastAPI integration:
- Caches `models/tuned_best_model.joblib` and `models/tuned_model_metadata.json` via `lru_cache`.
- Accepts raw 9-column records (`dict`, `list[dict]`, or `DataFrame`) without duplicating feature engineering or preprocessing.
- Strictly validates missing columns, null/empty strings, allowed category sets, `source_city != destination_city`, `duration > 0`, `days_left >= 1`, and finite numeric outputs.
- Existing `api/main.py` (`0` bytes) and `frontend/*` (`0` bytes) remain clean placeholders for Phases 6 and 7.

---

## 7. Limitations & Future Improvements
1. **High-Fare Business Variance:** Predictions above `₹70,000` systematically underpredict rare extreme fares because calendar date, fare-class sub-codes (e.g., Flex vs. Standard Business), and flight-specific codes (`1,561` values) are unavailable.
2. **Coarse Time Bins:** `departure_time` and `arrival_time` use 6 broad categorical bins rather than exact timestamps.
3. **Future Upgrades:** Quantile/conformal prediction intervals (especially for `Vistara_Business`), FastAPI `/predict` + `/metadata` endpoints (Phase 6), and automated unit/API tests (Phase 8).
