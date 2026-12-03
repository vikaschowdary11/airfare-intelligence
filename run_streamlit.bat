@echo off
setlocal
cd /d "%~dp0"

if not exist "models\tuned_best_model.joblib" (
    echo [ERROR] models\tuned_best_model.joblib is missing.
    pause
    exit /b 1
)

if not exist "models\tuned_model_metadata.json" (
    echo [ERROR] models\tuned_model_metadata.json is missing.
    pause
    exit /b 1
)

echo Starting AirFare Intelligence (Streamlit) on http://localhost:8501/
python -m streamlit run streamlit_app.py
pause
