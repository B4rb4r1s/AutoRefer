"""
clean_texts.py — Массовая очистка текстов публикаций в PostgreSQL.

Для каждой записи с source='17k' (по умолчанию), у которой clean_text IS NULL:
    1. Базовая очистка (BOM, пробелы, служебные маркеры).
    2. Удаление авторской аннотации из текста (если она есть).
    3. Запись результата в поле clean_text.

Использование:
    python3 clean_texts.py                              # source='17k', с удалением аннотаций
    python3 clean_texts.py --source 480 --no-remove-abstract
    python3 clean_texts.py --dsn "postgresql://user:1234@localhost:5432/articles"
    python3 clean_texts.py --all                        # обработать все, даже с clean_text IS NOT NULL
"""

from __future__ import annotations

import argparse
import logging
import sys

from db import Database
from preprocessing import TextCleaner, AbstractRemover

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Массовая очистка текстов публикаций",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default="17k", help="Значение поля source в publications")
    parser.add_argument("--dsn", default=None, help="DSN подключения к PostgreSQL")
    parser.add_argument("--all", action="store_true", help="Обработать все записи (не только с clean_text IS NULL)")
    parser.add_argument("--no-remove-abstract", action="store_true",
                        help="Не удалять авторскую аннотацию из текста")
    parser.add_argument("--no-remove-markers", action="store_true",
                        help="Не удалять служебные маркеры (УДК, DOI, ...)")
    parser.add_argument("--batch-size", type=int, default=500,
                        help="Размер пачки для вывода прогресса")
    args = parser.parse_args()

    # --- Инициализация ---
    db = Database(args.dsn) if args.dsn else Database()
    cleaner = TextCleaner(remove_service_markers=not args.no_remove_markers)
    remover = AbstractRemover() if not args.no_remove_abstract else None

    total = 0
    cleaned = 0
    abstract_removed = 0
    skipped_short = 0

    logger.info("Начинаю очистку текстов для source='%s'", args.source)
    if remover:
        logger.info("Удаление авторской аннотации: ВКЛЮЧЕНО")
    else:
        logger.info("Удаление авторской аннотации: ВЫКЛЮЧЕНО")

    try:
        for row in db.iter_publications_with_abstracts(
            source=args.source,
            only_dirty=not args.all,
        ):
            total += 1
            pub_id = row["id"]
            full_text = row["full_text"]
            author_abstract = row["author_abstract"]

            # Шаг 1: базовая очистка
            text = cleaner.clean(full_text)

            if not text:
                logger.warning("  pub_id=%d: пустой текст после очистки, пропуск", pub_id)
                skipped_short += 1
                continue

            # Шаг 2: удаление аннотации (если включено и аннотация есть)
            if remover and author_abstract:
                len_before = len(text)
                text = remover.remove(text, author_abstract)
                if len(text) < len_before:
                    abstract_removed += 1

            # Шаг 3: запись в БД
            db.update_clean_text(pub_id, text)
            cleaned += 1

            if total % args.batch_size == 0:
                logger.info("  ... обработано %d записей", total)

    finally:
        db.close()

    # --- Итоги ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("РЕЗУЛЬТАТЫ ОЧИСТКИ")
    logger.info("=" * 60)
    logger.info("  Всего обработано:         %d", total)
    logger.info("  Записано clean_text:      %d", cleaned)
    logger.info("  Аннотация удалена:        %d", abstract_removed)
    logger.info("  Пропущено (пустой текст): %d", skipped_short)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
