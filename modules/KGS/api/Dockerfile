# Образ с готовым тяжёлым окружением KGS (torch + transformers + flash-attn)
# собирается отдельно. Этот Dockerfile — поверх него: добавляет FastAPI и
# код API. Используйте build-arg BASE_IMAGE для указания базового образа.
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Зависимости API (тяжёлые уже стоят в base-образе).
# build-context = корень репозитория (см. docker-compose: context: .)
COPY modules/KGS/api/requirements.txt /app/api-requirements.txt
RUN pip install -r /app/api-requirements.txt

# Копируем сам KGS-код. Каталог должен совпадать с layout проекта,
# чтобы работали импорты `from src...`.
COPY modules/KGS /app/KGS

ENV PYTHONPATH=/app/KGS \
    KGS_CONFIG=/app/KGS/config.yaml

EXPOSE 8010

CMD ["uvicorn", "api.server:app", "--app-dir", "/app/KGS", "--host", "0.0.0.0", "--port", "8010"]
