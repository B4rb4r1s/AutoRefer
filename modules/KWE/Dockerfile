FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel
RUN pip install pybind11 numpy

# Copy requirements
COPY requirements.txt .
COPY download_models.py .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

RUN pip install fasttext --no-build-isolation
RUN python -m spacy download ru_core_news_sm
RUN python -m spacy download ru_core_news_md
RUN python -m spacy download ru_core_news_lg
# Copy application code
# COPY src/ ./src/

# Create models directory
# RUN mkdir -p /app/models
# RUN python download_models.py

# Create non-root user
# RUN useradd -m -u 1000 keuser && \
#     chown -R keuser:keuser /app
# USER keuser

# Expose API port (канон KWE — 8008; команда задаётся в docker-compose)
EXPOSE 8008

# Default command: run API server
# CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8008"]
