"""
Загрузка данных из cyberleninka.db (SQLite) в PostgreSQL.

Использование:
    python3 load_cyberleninka.py
    python3 load_cyberleninka.py --dsn "postgresql://user:1234@localhost:5533/articles"
    python3 load_cyberleninka.py --sqlite path/to/cyberleninka.db
"""

import argparse
import json
import sqlite3

from db import Database


DEFAULT_SQLITE = "cyberleninka.db"
SOURCE_LABEL = "17k"


def load_cyberleninka(db: Database, sqlite_path: str):
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("""
        SELECT title, full_text, abstract, keywords, scientific_field
        FROM articles
        WHERE full_text IS NOT NULL AND TRIM(full_text) != ''
    """)

    total = 0
    kw_total = 0

    for row in cur:
        pub_id = db.add_publication(
            title=row["title"],
            full_text=row["full_text"],
            tag=row["scientific_field"],
            source=SOURCE_LABEL,
        )

        # Авторский реферат
        abstract = (row["abstract"] or "").strip()
        if abstract:
            db.add_abstract(
                publication_id=pub_id,
                abstract_type="author",
                text=abstract,
            )

        # Ключевые слова
        kw_raw = (row["keywords"] or "").strip()
        if kw_raw:
            try:
                words = json.loads(kw_raw)
                if isinstance(words, list):
                    clean = [w.strip() for w in words if isinstance(w, str) and w.strip()]
                    if clean:
                        db.add_author_keywords(pub_id, clean)
                        kw_total += len(clean)
            except json.JSONDecodeError:
                print(f"  WARN pub_id={pub_id}: не удалось разобрать keywords JSON")

        total += 1
        if total % 1000 == 0:
            print(f"  ... загружено {total}")

    conn.close()
    print(f"\nГотово: загружено {total} публикаций, {kw_total} ключевых слов")


def main():
    parser = argparse.ArgumentParser(description="Загрузка cyberleninka.db в PostgreSQL")
    parser.add_argument("--dsn", default=None, help="DSN подключения к PostgreSQL")
    parser.add_argument("--sqlite", default=DEFAULT_SQLITE, help="Путь к SQLite файлу")
    args = parser.parse_args()

    db = Database(args.dsn) if args.dsn else Database()
    try:
        load_cyberleninka(db, args.sqlite)
    finally:
        db.close()


if __name__ == "__main__":
    main()
