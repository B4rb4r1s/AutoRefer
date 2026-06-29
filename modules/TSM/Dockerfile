# TSM — CPU-образ (Ф0). Лёгкие зависимости, без torch/bert_score.
# Семантическая метрика (BERTScore, Ф2) требует torch — ставится отдельно
# на сервере/GPU (см. requirements.txt и README).
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
RUN mkdir -p /app/profiles

EXPOSE 8020
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8020"]
