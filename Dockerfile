# Diabetic retinopathy screening API: FastAPI + TensorFlow CNN, with the training data baked in so retraining works in the cloud.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY models ./models
COPY reports ./reports
COPY data ./data

# Data acquisition step: download APTOS 2019 (250 MB parquet) and rebuild the same duplicate-aware split.
# Set --build-arg DOWNLOAD_DATA=0 when data/ is mounted as a volume instead (docker-compose does this).
ARG DOWNLOAD_DATA=1
RUN if [ "$DOWNLOAD_DATA" = "1" ]; then python -m src.data_acquisition && rm -rf data/incoming/*; fi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",8000)}/health')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --timeout-keep-alive 30"]
