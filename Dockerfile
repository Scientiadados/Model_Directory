# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN pip install --no-cache-dir poetry==1.7.1

# Configure Poetry: Don't create virtual env, install dependencies globally
ENV POETRY_NO_INTERACTION=1 \
    POETRY_VENV_IN_PROJECT=0 \
    POETRY_CACHE_DIR=/tmp/poetry_cache

# Copy dependency files
COPY pyproject.toml poetry.lock* ./

# Install Python dependencies
RUN poetry install --no-dev && rm -rf $POETRY_CACHE_DIR

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p data/01-raw data/02-preprocessed data/03-features data/04-predictions \
    logs models notebooks

# Set Python path
ENV PYTHONPATH=/app

# Default command (can be overridden)
CMD ["python", "Models/train.py", "--config", "config/local.yaml"]

