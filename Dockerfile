FROM python:3.12-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[dev]"

# Copy source code
COPY . .

# Expose ports: FastAPI (8000) + Streamlit (8501)
EXPOSE 8000 8501

# Railway / Cloud Run inject $PORT at runtime — fall back to 8000 for local.
CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
