FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py .
COPY api ./api
COPY src ./src
COPY frontend ./frontend
COPY reports/phase5 ./reports/phase5
COPY models/tuned_best_model.joblib ./models/tuned_best_model.joblib
COPY models/tuned_model_metadata.json ./models/tuned_model_metadata.json

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
