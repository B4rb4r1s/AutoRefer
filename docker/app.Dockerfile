# ─────────────────────────────────────────────────────────────────────────────
# Общий лёгкий web-образ AutoRefer: ОДИН образ для portal и TSM (раньше — два
# почти одинаковых Dockerfile). Запускается как несколько контейнеров с разными
# `command:`/портами (см. docker-compose). Код НЕ копируется в образ — подаётся
# томами в compose (portal: ./modules/portal/app, tsm: ./modules/TSM). Это и
# делает один образ пригодным для обоих сервисов.
#
# Контекст сборки — корень репозитория (нужен для COPY docker/app-requirements.txt).
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Системные зависимости для psycopg и сборки нативных колёс при необходимости.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY docker/app-requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# NLTK-данные для METEOR / word_tokenize (нужны лёгким метрикам).
RUN python -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('omw-1.4', quiet=True)"

# Опциональный bert-score (тяжёлый: torch+transformers). Включается build-arg'ом:
#   docker compose build --build-arg WITH_BERTSCORE=1
ARG WITH_BERTSCORE=0
RUN if [ "$WITH_BERTSCORE" = "1" ] || [ "$WITH_BERTSCORE" = "true" ] || [ "$WITH_BERTSCORE" = "yes" ]; then \
        pip install bert-score==0.3.13 evaluate==0.4.3 ; \
    fi

# Порты: 8080 (portal, uvicorn) и 8050 (TSM, Dash). Конкретный — в command/ports.
EXPOSE 8080 8050

# Dash слушает 0.0.0.0 при HOST=0.0.0.0 (TSM/app.py читает env).
ENV HOST=0.0.0.0

# Команда задаётся per-сервис в docker-compose (`command:`), т.к. образ общий.
CMD ["python", "-c", "import sys; sys.exit('Задайте command: в docker-compose (portal: uvicorn app.main:app; tsm: python app.py)')"]
