# Flask API image: SVD + ADAF-Rec inference using the pre-trained artifacts in models/
FROM python:3.12-slim
WORKDIR /app
# scikit-surprise compiles a C extension on install
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY Requirements.txt .
RUN pip install --no-cache-dir numpy && pip install --no-cache-dir -r Requirements.txt
COPY api ./api
COPY u.data movielens_100k.csv model_metadata.json ./
COPY models ./models
COPY reports ./reports
ENV FLASK_HOST=0.0.0.0
EXPOSE 5000
CMD ["python", "-m", "api.app"]
