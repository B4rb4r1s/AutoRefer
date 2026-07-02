# KGS-образ. Базовые (лёгкие) зависимости всегда; генератор (Transformers/torch)
# — опционально через ARG WITH_GENERATOR=1. Для GPU задайте CUDA-индекс torch
# через TORCH_INDEX_URL. По умолчанию образ лёгкий (dummy-генератор, контракт).
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Опциональный реальный генератор (Ф1). По умолчанию выключено, torch не тянется.
#   docker build --build-arg WITH_GENERATOR=1 .
ARG WITH_GENERATOR=1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements-generator.txt ./
RUN if [ "$WITH_GENERATOR" = "1" ]; then \
        pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} torch && \
        pip install --no-cache-dir -r requirements-generator.txt ; \
    fi

COPY src ./src
COPY scripts ./scripts
COPY web ./web
RUN mkdir -p /app/runs

EXPOSE 8010
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8010"]
