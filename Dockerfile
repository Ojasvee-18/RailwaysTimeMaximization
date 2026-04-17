FROM python:3.10-slim

WORKDIR /app

# Install system deps for psycopg2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-lite.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --default-timeout=200 -r requirements-lite.txt

COPY rail_traffic_ai/ ./rail_traffic_ai/

# Default: run the dashboard
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "5000"]
