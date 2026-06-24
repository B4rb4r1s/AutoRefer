"""
Загрузка датасета dataset-480.json в PostgreSQL.

Использование:
    python3 load_dataset.py                          # параметры по умолчанию
    python3 load_dataset.py --dsn "postgresql://user:1234@localhost:5432/articles"
    python3 load_dataset.py --json path/to/dataset.json
"""

import argparse
import json
import sys

from db import Database


DEFAULT_JSON = "dataset-480/dataset-480.json"
SOURCE_LABEL = "480"


def load_dataset(db: Database, json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total = 0
    skipped = 0

    for doc in data:
        text = (doc.get("text") or "").strip()
        if not text:
            skipped += 1
            print(f"  SKIP {doc.get('doc_id', '?')}: пустой текст")
            continue

        pub_id = db.add_publication(
            title=doc["name"],
            full_text=text,
            tag=doc["doc_id"],
            source=SOURCE_LABEL,
        )

        summary = (doc.get("target-summary") or "").strip()
        if summary:
            db.add_abstract(
                publication_id=pub_id,
                abstract_type="author",
                text=summary,
            )

        total += 1

    print(f"\nГотово: загружено {total}, пропущено {skipped}")


def main():
    parser = argparse.ArgumentParser(description="Загрузка dataset-480 в БД")
    parser.add_argument("--dsn", default=None, help="DSN подключения к PostgreSQL")
    parser.add_argument("--json", default=DEFAULT_JSON, help="Путь к JSON-файлу")
    args = parser.parse_args()

    db = Database(args.dsn) if args.dsn else Database()
    try:
        load_dataset(db, args.json)
    finally:
        db.close()


if __name__ == "__main__":
    main()
