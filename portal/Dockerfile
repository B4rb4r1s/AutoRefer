# Portal — лёгкий образ (без torch/моделей: portal не считает и не грузит).
#
# Сборка из КОРНЯ репозитория (нужен общий слой data/):
#   docker build -f portal/Dockerfile -t autorefer-portal .
#
# Адреса сервисов и DSN — через окружение (KWE_URL, KGS_URL, TSM_URL, DB_DSN).

FROM python:3.11-slim

WORKDIR /app

COPY portal/requirements.txt /app/portal/requirements.txt
RUN pip install --no-cache-dir -r /app/portal/requirements.txt

# Общий слой данных: db.py (доступ к БД), preprocessing.py (очистка текста),
# ingest.py (разбор PDF для загрузки корпуса), migrations/ (DDL, применяется
# на старте идемпотентно).
COPY data/db.py data/preprocessing.py data/ingest.py /app/data/
COPY data/migrations /app/data/migrations

COPY portal /app/portal

WORKDIR /app/portal
EXPOSE 8080

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"]
