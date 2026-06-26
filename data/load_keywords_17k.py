"""
Загрузка извлечённых ключевых слов из dataset-SM-17k.json в PostgreSQL.

Связывает записи с публикациями по title (source='17k').
Ключевые слова записываются с extraction_method = "KWE".

Использование:
    python3 load_keywords_17k.py
    python3 load_keywords_17k.py --json path/to/dataset-SM-17k.json
    python3 load_keywords_17k.py --dsn "postgresql://user:1234@localhost:5432/articles"
"""

import argparse
import json
import logging

from db import Database

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_JSON = "dataset-17k/dataset-SM-17k.json"
SOURCE = "17k"
METHOD_NAME = "KWE"


def build_title_index(db: Database) -> dict[str, int]:
    """Построить словарь title → publication_id для source='17k'."""
    index = {}
    with db.cursor(commit=False) as cur:
        cur.execute(
            "SELECT id, title FROM publications WHERE source = %s",
            (SOURCE,),
        )
        for row in cur:
            index[row["title"]] = row["id"]
    logger.info("Индекс публикаций: %d записей", len(index))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка извлечённых ключевых слов 17k")
    parser.add_argument("--json", default=DEFAULT_JSON, help="Путь к JSON-файлу")
    parser.add_argument("--dsn", default=None, help="DSN подключения к PostgreSQL")
    args = parser.parse_args()

    db = Database(args.dsn) if args.dsn else Database()

    try:
        # Регистрируем метод извлечения
        method_id = db.add_extraction_method(METHOD_NAME)
        logger.info("extraction_method '%s' → id=%d", METHOD_NAME, method_id)

        # Индекс title → pub_id
        title_index = build_title_index(db)

        # Потоковое чтение JSON (файл ~924 MB, но записей ~17k)
        logger.info("Чтение %s ...", args.json)
        with open(args.json, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("Записей в JSON: %d", len(data))

        total = 0
        matched = 0
        not_found = 0
        kw_total = 0

        for doc in data:
            total += 1
            title = doc.get("title", "")
            pub_id = title_index.get(title)

            if pub_id is None:
                not_found += 1
                if not_found <= 5:
                    logger.warning("  Не найдена публикация: '%s'", title[:80])
                continue

            keywords = doc.get("keywords", [])
            if not keywords:
                matched += 1
                continue

            kw_pairs = []
            for kw in keywords:
                form = kw.get("surface_form", "").strip()
                score = kw.get("score", 0.0)
                if form:
                    kw_pairs.append((form, score))

            if kw_pairs:
                db.add_extracted_keywords(pub_id, method_id, kw_pairs)
                kw_total += len(kw_pairs)

            matched += 1

            if total % 1000 == 0:
                logger.info("  ... обработано %d / %d", total, len(data))

        logger.info("")
        logger.info("=" * 60)
        logger.info("РЕЗУЛЬТАТЫ")
        logger.info("=" * 60)
        logger.info("  Всего в JSON:          %d", total)
        logger.info("  Сопоставлено с БД:     %d", matched)
        logger.info("  Не найдено в БД:       %d", not_found)
        logger.info("  Ключевых слов записано: %d", kw_total)
        logger.info("=" * 60)

    finally:
        db.close()


if __name__ == "__main__":
    main()
