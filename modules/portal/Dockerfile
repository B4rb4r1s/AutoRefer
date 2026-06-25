FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

# NLTK-данные для METEOR и word_tokenize
RUN python -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('omw-1.4', quiet=True)"

# Опциональная установка bert-score (тяжёлая, тянет torch+transformers).
# Включается через build-arg:
#   docker build --build-arg WITH_BERTSCORE=1 -t portal:bs .
# При значении "1"/"true"/"yes" пакет ставится; иначе — нет.
ARG WITH_BERTSCORE=0
RUN if [ "$WITH_BERTSCORE" = "1" ] || [ "$WITH_BERTSCORE" = "true" ] || [ "$WITH_BERTSCORE" = "yes" ]; then \
        pip install bert-score==0.3.13 ; \
    fi

COPY app /app/app

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
