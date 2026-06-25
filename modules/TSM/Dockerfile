FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Системные зависимости для psycopg + сборка нативных колёс при необходимости
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

# NLTK-данные
RUN python -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('omw-1.4', quiet=True)"

# Опциональная установка BERTScore (см. portal/Dockerfile)
ARG WITH_BERTSCORE=0
RUN if [ "$WITH_BERTSCORE" = "1" ] || [ "$WITH_BERTSCORE" = "true" ] || [ "$WITH_BERTSCORE" = "yes" ]; then \
        pip install bert-score==0.3.13 ; \
    fi

# Сам код TSM монтируется как volume (см. docker-compose), но на случай
# самостоятельного docker run копируем его внутрь.
COPY . /app

EXPOSE 8050

# Dash по умолчанию слушает 127.0.0.1; принудительно поднимаем на 0.0.0.0
# чтобы контейнер был доступен извне.
ENV HOST=0.0.0.0 \
    PORT=8050

CMD ["python", "app.py"]
