# Python ML inference microservice: SVD + ADAF-Rec using the pre-trained artifacts in models/
# Build context is the repository root (see compose.yaml).
FROM python:3.12-slim
WORKDIR /app
# scikit-surprise compiles a C extension on install
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY ml-service/requirements.txt .
RUN pip install --no-cache-dir numpy && pip install --no-cache-dir -r requirements.txt
COPY api ./api
COPY dataset/u.data dataset/movielens_100k.csv ./dataset/
COPY model_metadata.json ./
COPY models ./models
COPY reports ./reports
ENV FLASK_HOST=0.0.0.0
EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=10 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/api/health')"
CMD ["python", "-m", "api.app"]
