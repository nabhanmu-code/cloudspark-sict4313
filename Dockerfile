# Web application image: Flask + Spark client (spark-submit) + Java runtime.
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

ENV PYTHONPATH=/app \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000

EXPOSE 8000
CMD ["python", "-m", "flask", "--app", "cloudspark.app", "run", "--host", "0.0.0.0", "--port", "8000"]
