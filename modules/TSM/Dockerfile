# TSM-образ. Базовые (лёгкие) зависимости всегда; BERTScore (torch) — опционально
# через ARG WITH_BERTSCORE=1. Для GPU задайте CUDA-индекс через TORCH_INDEX_URL.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Опциональная тяжёлая семантика (бриф §3). По умолчанию выключено и не тянет torch.
#   docker build --build-arg WITH_BERTSCORE=1 .
ARG WITH_BERTSCORE=1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements-bertscore.txt ./
RUN if [ "$WITH_BERTSCORE" = "1" ]; then \
        pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} torch && \
        pip install --no-cache-dir bert-score ; \
    fi

# Опциональный дашборд (Dash + Plotly). По умолчанию включён.
#   docker build --build-arg WITH_DASHBOARD=0 .   # собрать без дашборда
ARG WITH_DASHBOARD=1
COPY requirements-dashboard.txt ./
RUN if [ "$WITH_DASHBOARD" = "1" ]; then \
        pip install --no-cache-dir -r requirements-dashboard.txt ; \
    fi

COPY src ./src
COPY scripts ./scripts
COPY dashboard ./dashboard
RUN mkdir -p /app/profiles

# API — 8020; дашборд (python -m dashboard) — 8050.
EXPOSE 8020 8050
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8020"]
