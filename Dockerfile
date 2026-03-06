FROM python:3.11-slim

WORKDIR /app

RUN groupadd -g 10001 appuser && useradd -m -u 10001 -g appuser appuser

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ /app/backend/
COPY models/ /app/models/

# Create data directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/embeddings /app/data/chroma
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
