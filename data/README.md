# data/ — слой данных и БД

Рабочий каталог данных и доступа к PostgreSQL (переименован из `DATA/`, ADR-0003).

Структура:
- **Схема и доступ:** `db.py` (класс `Database`), `schema.sql`, `articles.sql`,
  `migrations/` (DDL-миграции), `check_db.sql`, `fix_keywords_case.sql`.
- **Загрузчики/препроцессинг:** `load_*.py`, `clean_texts.py`, `preprocessing.py`, `init_db.sh`.
- **Контейнеризация:** `Dockerfile`, `docker-compose.yaml` (локальный postgres для smoke).
- **Runtime-данные (вне VCS, см. корневой `.gitignore`):** `articles_pgdata/` (том PG),
  `DB_backup/`, `2026-04_PDF/`, `*.db`, `load_*_progress.json`.

Импорт из модулей: `data/db.py` подключается поиском каталога `data/` вверх по дереву
(`modules/TSM/tsm_db.py`, `modules/KGS/src/db_reader.py`) или как пакет `from data.db import …`.

---

Модуль для работы с БД автоматического реферирования.

Примеры использования:
```python
from db import Database

db = Database()                         # подключение с параметрами по умолчанию
db = Database("postgresql://u:p@host/dbname")  # или произвольный DSN

# --- Публикации ---
pub_id = db.add_publication(title="...", full_text="...", tag="ИТ")
db.update_clean_text(pub_id, "очищенный текст")

# --- Ключевые слова ---
db.add_author_keywords(pub_id, ["нейросеть", "NLP"])
method_id = db.add_extraction_method("TF-IDF")
db.add_extracted_keywords(pub_id, method_id, [("нейросеть", 0.85), ("токен", 0.62)])

# --- Рефераты ---
model_id = db.add_model("mBART", version="large-cc25")
abs_id   = db.add_abstract(pub_id, "machine", "Текст реферата...", model_id=model_id)

# --- Метрики ---
db.add_metric(pub_id, abs_id, "text_vs_machine", "ROUGE-1", 0.45)
db.add_metric(pub_id, author_abs_id, "text_vs_author", "BERTScore", 0.64)
db.add_metric(pub_id, author_abs_id, "author_vs_machine", "BERTScore", 0.78, compared_with_abstract_id=abs_id)
```

Очистка текста:
```python
from preprocessing import TextCleaner

cleaner = TextCleaner()
clean_text = cleaner.clean(raw_text)  # без удаления аннотации
```