# Airfare Price Estimation

End-to-end Indian domestic airfare price estimation system built with Python, Pandas, NumPy, Scikit-learn, FastAPI, HTML/CSS/JavaScript, and Chart.js using the Kaggle **Indian Flight Price Prediction** dataset (`Clean_Dataset.csv`).

## Project Structure

```text
airfare-price-estimation/
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, lifespan, CORS, timing middleware, endpoints
│   ├── schemas.py           # Pydantic v2 request/response schemas
│   ├── service.py           # Cached inference & Phase 5 insights service
│   └── settings.py          # Environment-driven configuration (.env support)
├── dataset/
│   └── Clean_Dataset.csv    # Kaggle Indian Flight Price Prediction dataset (300,153 rows)
├── frontend/
│   ├── index.html           # AirFare Intelligence dashboard UI
│   ├── css/
│   │   └── style.css        # Responsive desktop/tablet/mobile styles
│   └── js/
│       ├── api.js           # Centralized Fetch API client
│       ├── charts.js        # Chart.js analytics visualizations
│       └── app.js           # Form validation, prediction, batch queue & UI state
├── models/
│   ├── best_model.joblib
│   ├── model_metadata.json
│   ├── tuned_best_model.joblib
│   └── tuned_model_metadata.json
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── phase4/
│   └── phase5/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── tune.py
│   ├── feature_importance.py
│   ├── predict.py
│   ├── phase5_final_evaluation.py
│   ├── phase5_prediction_scenarios.py
│   └── phase5_error_analysis.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
├── .env.example
├── config.py
├── requirements.txt
└── README.md
```

## Setup & Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `Clean_Dataset.csv` from [Kaggle Flight Price Prediction](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) into `dataset/Clean_Dataset.csv`.
3. Optionally copy `.env.example` to `.env` to customize CORS origins, `MAX_BATCH_SIZE`, or logging level.

## Frozen Model Performance (60,031 Held-Out Test Rows)

- **Model:** Phase 4 Tuned `RandomForestRegressor` (`n_estimators=80, max_depth=28, min_samples_split=10, min_samples_leaf=2, max_features=0.8`) inside a Scikit-learn `Pipeline` (`feature_engineering → preprocessor → regressor`)
- **Test MAE:** `₹1,124.96`
- **Test RMSE:** `₹2,649.36`
- **Test R²:** `0.986404`
- **Compressed Artifact:** `models/tuned_best_model.joblib` (`60.38 MiB`)

## Running the FastAPI Backend

Start the API server locally:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive documentation is available at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

## API Endpoints & Usage Examples

### `GET /health`
```bash
curl http://127.0.0.1:8000/health
```

### `GET /metadata`
```bash
curl http://127.0.0.1:8000/metadata
```

### `POST /predict`
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "airline": "Vistara",
    "source_city": "Delhi",
    "departure_time": "Morning",
    "stops": "zero",
    "arrival_time": "Afternoon",
    "destination_city": "Mumbai",
    "class": "Economy",
    "duration": 2.25,
    "days_left": 7
  }'
```

### `POST /predict/batch`
```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {
        "airline": "Indigo",
        "source_city": "Delhi",
        "departure_time": "Morning",
        "stops": "zero",
        "arrival_time": "Afternoon",
        "destination_city": "Mumbai",
        "class": "Economy",
        "duration": 2.17,
        "days_left": 15
      }
    ]
  }'
```

### `GET /insights`
```bash
curl http://127.0.0.1:8000/insights
```

## Running the Frontend Dashboard (AirFare Intelligence)

### Single-Command Mode (Recommended)
Run **only** the FastAPI server (or double-click `run_dashboard.bat` on Windows), which now serves the frontend dashboard directly on `/`:
```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

### Separate Frontend Server Mode (Optional)
1. Start the FastAPI backend on port `8000`:
   ```bash
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
2. In a second terminal, serve the static frontend on port `5500` (included in `ALLOWED_ORIGINS`):
   ```bash
   python -m http.server 5500 --directory frontend --bind 127.0.0.1
   ```
3. Open `http://127.0.0.1:5500` in your browser. (You can override the backend URL with `?api=http://127.0.0.1:8000`.)

## Running & Deploying with Streamlit

Run the standalone Streamlit app locally:
```bash
python -m streamlit run streamlit_app.py
```

For **Streamlit Community Cloud** (`share.streamlit.io`), push the repository to GitHub (excluding the `136.42 MiB` Phase 3 baseline `models/best_model.joblib` so all files stay under GitHub's 100 MB limit; `models/tuned_best_model.joblib` is `60.38 MiB` and `reports/phase5/*.csv` are small) and set **Main file path** to `streamlit_app.py`.

## Running Tests

```bash
# Run full unit, pipeline, API, and integration suite (52 passed; browser E2E skipped by default)
python -m pytest -v --cov=src.data_loader --cov=src.preprocessing --cov=src.feature_engineering --cov=src.predict --cov=src.evaluate --cov=api --cov-report=term-missing

# Include real headless Microsoft Edge end-to-end browser workflows
RUN_BROWSER_E2E=1 python -m pytest tests/test_frontend_integration.py -v
```
