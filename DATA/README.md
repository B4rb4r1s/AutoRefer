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