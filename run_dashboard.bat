@echo off
setlocal
cd /d "%~dp0"

if not exist "models\tuned_best_model.joblib" (
    echo [ERROR] models\tuned_best_model.joblib is missing.
    echo Make sure tuned_best_model.joblib and tuned_model_metadata.json are inside the models folder.
    pause
    exit /b 1
)

if not exist "models\tuned_model_metadata.json" (
    echo [ERROR] models\tuned_model_metadata.json is missing.
    echo Make sure tuned_best_model.joblib and tuned_model_metadata.json are inside the models folder.
    pause
    exit /b 1
)

echo Starting AirFare Intelligence Dashboard + API on http://127.0.0.1:8000/
echo Keep this window open while using the dashboard. Press Ctrl+C to stop.
start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000/"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
pause
