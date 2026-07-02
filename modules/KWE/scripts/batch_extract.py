#!/usr/bin/env python3
"""
Массовое извлечение ключевых слов из публикаций в PostgreSQL.

Читает публикации из БД (фильтрация по source / tag),
извлекает ключевые слова с помощью KWE-пайплайна
и записывает результат обратно в таблицу publication_keywords.

Использование:
    # Обработать все публикации с source='17k'
    python batch_extract.py --source 17k --method "KWE-v0.3"

    # Фильтр по тегу, ограничение top-k
    python batch_extract.py --source 17k --tag ИТ --method "KWE-v0.3" --top-k 20

    # Свой DSN и конфиг
    python batch_extract.py --source 480 --method "KWE-test" \
        --dsn "postgresql://user:pass@host:5432/db" \
        --config config.example.yml

    # Подробный лог
    python batch_extract.py --source 17k --method "KWE-v0.3" -v
"""

import sys
import argparse
import logging
import time
from pathlib import Path
from typing import Optional

# --- Путь к модулю Database (ищем data/ вверх по дереву) --------------------
_here = Path(__file__).resolve()
_data_dir = next((p / "data" for p in _here.parents if (p / "data" / "db.py").exists()),
                 _here.parents[3] / "data")
sys.path.insert(0, str(_data_dir))
from db import Database  # noqa: E402

from src.service import KeywordExtractionService  # noqa: E402
from src.config import ExtractionConfig, load_config  # noqa: E402
from src.kwe_types import Document  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def get_text(pub: dict) -> Optional[str]:
    """Вернуть clean_text (приоритет) или full_text. None, если оба пусты."""
    text = (pub.get("clean_text") or "").strip()
    if text:
        return text
    text = (pub.get("full_text") or "").strip()
    return text if text else None


def confirm(prompt: str) -> bool:
    """Спросить пользователя y/n."""
    while True:
        ans = input(f"{prompt} [y/n]: ").strip().lower()
        if ans in ("y", "yes", "д", "да"):
            return True
        if ans in ("n", "no", "н", "нет"):
            return False


# ---------------------------------------------------------------------------
# Основная логика
# ---------------------------------------------------------------------------

def run(
    db: Database,
    service: KeywordExtractionService,
    method_name: str,
    source: Optional[str],
    tag: Optional[str],
):
    # 1. Регистрируем метод извлечения
    method_id = db.add_extraction_method(method_name)
    logger.info("Метод извлечения: '%s' (id=%d)", method_name, method_id)

    # 2. Считаем публикации
    total = db.count_publications_filtered(source=source, tag=tag)
    if total == 0:
        logger.warning("Не найдено публикаций по заданным фильтрам.")
        return

    logger.info("Публикаций по фильтру: %d", total)

    # 3. Проверяем, есть ли уже извлечённые KW для этого метода
    already = db.count_publications_with_extracted_keywords(
        extraction_method_id=method_id, source=source, tag=tag,
    )
    overwrite = False
    if already > 0:
        logger.info(
            "Из них %d уже имеют извлечённые КС методом '%s'.",
            already,
            method_name,
        )
        overwrite = confirm(
            f"Удалить старые КС для этих {already} публикаций и перезаписать?"
        )
        if not overwrite:
            logger.info("Публикации с существующими КС будут пропущены.")

    # 4. Обработка
    processed = 0
    skipped = 0
    failed = 0
    t0 = time.time()

    for pub in db.iter_publications_filtered(source=source, tag=tag):
        pub_id: int = pub["id"]
        title: str = pub.get("title", "")

        # Проверяем наличие старых KW
        existing_kw = db.get_keywords(pub_id, source="extracted")
        has_kw_for_method = any(
            kw.get("method") == method_name for kw in existing_kw
        )

        if has_kw_for_method:
            if overwrite:
                db.delete_extracted_keywords(pub_id, method_id)
            else:
                skipped += 1
                continue

        # Получаем текст
        text = get_text(pub)
        if not text:
            logger.warning("[id=%d] Пустой текст, пропуск.", pub_id)
            skipped += 1
            continue

        # Извлекаем ключевые слова
        try:
            doc = Document(doc_id=str(pub_id), text=text)
            result = service.extract(doc)
        except Exception:
            logger.exception("[id=%d] Ошибка извлечения, пропуск.", pub_id)
            failed += 1
            continue

        # Формируем список (surface_form, score) для записи в БД
        kw_pairs = [
            (kw.surface_form, kw.score) for kw in result.keywords
        ]

        if kw_pairs:
            db.add_extracted_keywords(pub_id, method_id, kw_pairs)

        processed += 1
        elapsed = time.time() - t0
        avg = elapsed / processed
        logger.info(
            "[%d/%d] id=%d  KW=%d  avg=%.2fs  «%s»",
            processed + skipped + failed,
            total,
            pub_id,
            len(kw_pairs),
            avg,
            title[:60],
        )

    # 5. Итоги
    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("Готово за %.1f с.", elapsed)
    logger.info("  Обработано : %d", processed)
    logger.info("  Пропущено  : %d", skipped)
    logger.info("  Ошибок     : %d", failed)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Массовое извлечение КС из PostgreSQL и запись обратно в БД",
    )
    p.add_argument("--source", type=str, default=None, help="Фильтр по полю source")
    p.add_argument("--tag", type=str, default=None, help="Фильтр по полю tag")
    p.add_argument(
        "--method", "-m", type=str, required=True,
        help="Имя метода извлечения (extraction_methods.name)",
    )
    p.add_argument(
        "--config", "-c", type=str, default=None,
        help="Путь к YAML-конфигу KWE (по умолчанию — встроенные значения)",
    )
    p.add_argument("--top-k", type=int, default=None, help="Количество КС на документ")
    p.add_argument(
        "--dsn", type=str, default=None,
        help="DSN подключения к PostgreSQL (по умолчанию из db.py)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Подробный лог")
    return p.parse_args()


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Конфигурация KWE
    if args.config:
        config = load_config(args.config)
    else:
        config = ExtractionConfig()

    if args.top_k is not None:
        config.top_k = args.top_k

    # Подключение к БД
    db = Database(args.dsn) if args.dsn else Database()

    # Инициализация KWE (тяжёлые модели загружаются здесь)
    logger.info("Инициализация KWE-пайплайна...")
    service = KeywordExtractionService(config)

    try:
        run(db, service, args.method, args.source, args.tag)
    except KeyboardInterrupt:
        logger.info("\nПрервано пользователем.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
