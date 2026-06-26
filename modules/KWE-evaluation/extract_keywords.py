#!/usr/bin/env python3
"""
Извлечение ключевых слов из публикаций в БД.

Использование:
    python extract_keywords.py --source 17k --methods all --top-k 20
    python extract_keywords.py --source 480 --methods rake,yake --top-k 10
    python extract_keywords.py --methods tfidf,bm25 --source cyberleninka
    python extract_keywords.py --list-sources
"""

import sys
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

# ---- path к модулю БД (ищем data/ вверх по дереву) ----
_here = Path(__file__).resolve()
_data_dir = next((p / "data" for p in _here.parents if (p / "data" / "db.py").exists()),
                 _here.parents[2] / "data")
sys.path.insert(0, str(_data_dir))
from db import Database

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ALL_METHODS = [
    "tfidf", "bm25", "rake", "yake",
    "textrank", "spacy", "keybert", "rutermextract",
]
CORPUS_METHODS = {"tfidf", "bm25"}


def _get_extractor_class(name: str):
    """Lazy-import extractor class to avoid heavy transitive deps at startup."""
    if name == "tfidf":
        from baselines.tfidf_extractor import TfidfExtractor
        return TfidfExtractor
    if name == "bm25":
        from baselines.bm25_extractor import BM25Extractor
        return BM25Extractor
    if name == "rake":
        from baselines.rake_extractor import RakeExtractor
        return RakeExtractor
    if name == "yake":
        from baselines.yake_extractor import YakeExtractor
        return YakeExtractor
    if name == "textrank":
        from baselines.textrank_extractor import TextRankExtractor
        return TextRankExtractor
    if name == "spacy":
        from baselines.spacy_extractor import SpacyExtractor
        return SpacyExtractor
    if name == "keybert":
        from baselines.keybert_extractor import KeyBERTExtractor
        return KeyBERTExtractor
    if name == "rutermextract":
        from baselines.rutermextract_extractor import RuTermExtractExtractor
        return RuTermExtractExtractor
    return None


# ------------------------------------------------------------------
# Вспомогательные функции для работы с БД
# ------------------------------------------------------------------

def get_text(pub: dict) -> str:
    """clean_text, если есть, иначе full_text."""
    return pub["clean_text"] or pub["full_text"]


def fetch_publications(db: Database, source: Optional[str] = None) -> list:
    with db.cursor(commit=False) as cur:
        if source:
            cur.execute(
                "SELECT id, title, full_text, clean_text "
                "FROM publications WHERE source = %s ORDER BY id",
                (source,),
            )
        else:
            cur.execute(
                "SELECT id, title, full_text, clean_text "
                "FROM publications ORDER BY id"
            )
        return cur.fetchall()


def list_sources(db: Database):
    with db.cursor(commit=False) as cur:
        cur.execute(
            "SELECT source, COUNT(*) AS cnt "
            "FROM publications GROUP BY source ORDER BY source"
        )
        return cur.fetchall()


def existing_pub_ids_for_method(db: Database, method_id: int, pub_ids: list) -> list:
    """Вернуть publication_id, для которых уже есть extracted-KW этим методом."""
    if not pub_ids:
        return []
    with db.cursor(commit=False) as cur:
        cur.execute(
            "SELECT DISTINCT publication_id FROM publication_keywords "
            "WHERE extraction_method_id = %s "
            "  AND source = 'extracted' "
            "  AND publication_id = ANY(%s)",
            (method_id, pub_ids),
        )
        return [r["publication_id"] for r in cur.fetchall()]


def delete_extracted_keywords(db: Database, method_id: int, pub_ids: list):
    if not pub_ids:
        return
    with db.cursor() as cur:
        cur.execute(
            "DELETE FROM publication_keywords "
            "WHERE extraction_method_id = %s "
            "  AND source = 'extracted' "
            "  AND publication_id = ANY(%s)",
            (method_id, pub_ids),
        )


# ------------------------------------------------------------------
# Интерактив: перезаписать / пропустить
# ------------------------------------------------------------------

def ask_overwrite(method_name: str, count: int) -> str:
    while True:
        ans = input(
            f"\nМетод '{method_name}': {count} публикаций уже имеют извлечённые КС.\n"
            f"  [o] Перезаписать  [s] Пропустить\n"
            f"  Выбор [o/s]: "
        ).strip().lower()
        if ans in ("o", "п"):
            return "overwrite"
        if ans in ("s", "с"):
            return "skip"
        print("  Введите 'o' (overwrite) или 's' (skip).")


# ------------------------------------------------------------------
# Основной пайплайн
# ------------------------------------------------------------------

# pub_id -> [(keyword, score), ...]
ExtractedMap = Dict[int, List[Tuple[str, float]]]


def _extract_keywords(
    extractor,
    publications: list,
    top_k: int,
    method_name: str,
) -> Tuple[ExtractedMap, int]:
    """Чистое извлечение КС (без записи в БД). Возвращает результаты и кол-во ошибок."""
    results: ExtractedMap = {}
    fail = 0

    for pub in tqdm(publications, desc=f"  {method_name}", unit="doc"):
        text = get_text(pub)
        if not text or not text.strip():
            continue
        try:
            kws = extractor.extract_with_scores(text, top_k=top_k)
            if kws:
                results[pub["id"]] = [(kw.keyword, kw.score) for kw in kws]
        except Exception as exc:
            log.warning("pub_id=%d: %s", pub["id"], exc)
            fail += 1

    return results, fail


def _save_to_db(db: Database, method_id: int, results: ExtractedMap):
    """Запись извлечённых КС в БД (batch-режим)."""
    for pub_id, pairs in results.items():
        db.add_extracted_keywords(pub_id, method_id, pairs)


def _extract_and_save_immediate(
    extractor,
    publications: list,
    top_k: int,
    method_name: str,
    db: Database,
    method_id: int,
) -> Tuple[int, int, float, float]:
    """
    Извлечение с немедленной записью в БД после каждого документа.

    Замеры времени производятся раздельно: t_extract — чистое извлечение,
    t_db — чистая запись. Оба замера корректны, несмотря на чередование.

    Возвращает: (docs_ok, docs_fail, t_extract_sec, t_db_sec).
    """
    ok = 0
    fail = 0
    t_extract = 0.0
    t_db = 0.0

    for pub in tqdm(publications, desc=f"  {method_name}", unit="doc"):
        text = get_text(pub)
        if not text or not text.strip():
            continue
        try:
            t0 = time.perf_counter()
            kws = extractor.extract_with_scores(text, top_k=top_k)
            t_extract += time.perf_counter() - t0

            if kws:
                pairs = [(kw.keyword, kw.score) for kw in kws]
                t0 = time.perf_counter()
                db.add_extracted_keywords(pub["id"], method_id, pairs)
                t_db += time.perf_counter() - t0
                ok += 1
        except Exception as exc:
            log.warning("pub_id=%d: %s", pub["id"], exc)
            fail += 1

    return ok, fail, t_extract, t_db


def run_extraction(
    db: Database,
    publications: list,
    methods: List[str],
    top_k: int,
    source: Optional[str],
    benchmark: bool = False,
    cache_dir: Optional[Path] = None,
    write_mode: str = "batch",
):
    pub_ids = [p["id"] for p in publications]
    corpus_texts = [get_text(p) for p in publications]
    timing: Dict[str, dict] = {}

    for method_name in methods:
        print(f"\n{'=' * 60}")
        print(f"  Метод: {method_name.upper()}")
        print(f"{'=' * 60}")

        # ---- создать экстрактор ----
        cls = _get_extractor_class(method_name)
        if cls is None:
            log.error("Неизвестный метод: %s", method_name)
            continue

        try:
            extractor = cls()
        except Exception as exc:
            log.error("Не удалось создать %s: %s", method_name, exc)
            continue

        # ---- зарегистрировать метод в БД (не в benchmark-режиме) ----
        method_id = None
        if not benchmark:
            method_id = db.add_extraction_method(method_name)

            # ---- проверить дубли ----
            existing = existing_pub_ids_for_method(db, method_id, pub_ids)
            if existing:
                action = ask_overwrite(method_name, len(existing))
                if action == "skip":
                    log.info("Пропуск метода %s", method_name)
                    continue
                delete_extracted_keywords(db, method_id, existing)
                log.info("Удалены старые КС для %d публикаций", len(existing))

        # ---- корпус для TF-IDF / BM25 ----
        t_corpus = 0.0
        if method_name in CORPUS_METHODS:
            loaded_from_cache = False
            if cache_dir is not None:
                cache_file = cache_dir / f"{method_name}_{source or 'all'}.joblib"
                if cache_file.exists():
                    log.info("Загрузка корпуса из кэша: %s", cache_file)
                    t0 = time.perf_counter()
                    loaded_from_cache = extractor.load_corpus(str(cache_file))
                    t_corpus = time.perf_counter() - t0

            if not loaded_from_cache:
                log.info(
                    "Построение корпуса (%d документов, source=%s)...",
                    len(corpus_texts),
                    source or "all",
                )
                t0 = time.perf_counter()
                extractor.set_corpus(corpus_texts)
                t_corpus = time.perf_counter() - t0

                if cache_dir is not None:
                    extractor.save_corpus(str(cache_file))
                    log.info("Корпус сохранён в кэш: %s", cache_file)

        # ---- извлечение + запись в БД ----
        t_db = 0.0

        if not benchmark and write_mode == "immediate":
            # Режим immediate: запись в БД сразу после каждого документа.
            # Замеры extraction и db_write производятся раздельно.
            log.info("Извлечение + запись в БД сразу (top_k=%d, режим=immediate)...", top_k)
            ok, fail, t_extract, t_db = _extract_and_save_immediate(
                extractor, publications, top_k, method_name, db, method_id
            )
        else:
            # Режим batch (или benchmark): сначала весь корпус в память, потом запись.
            log.info("Извлечение КС (top_k=%d, режим=%s)...", top_k,
                     "benchmark" if benchmark else "batch")
            t0 = time.perf_counter()
            results, fail = _extract_keywords(extractor, publications, top_k, method_name)
            t_extract = time.perf_counter() - t0
            ok = len(results)

            if not benchmark:
                log.info("Запись в БД (%d документов)...", ok)
                t0 = time.perf_counter()
                _save_to_db(db, method_id, results)
                t_db = time.perf_counter() - t0

        # ---- итоги ----
        timing[method_name] = {
            "corpus_sec": t_corpus,
            "extract_sec": t_extract,
            "db_write_sec": t_db,
            "docs_ok": ok,
            "docs_fail": fail,
        }

        log.info(
            "%s: docs=%d  ошибки=%d  |  корпус=%.2fs  извлечение=%.2fs  запись_БД=%.2fs",
            method_name, ok, fail, t_corpus, t_extract, t_db,
        )

    # ---- сводная таблица ----
    if timing:
        print(f"\n{'=' * 72}")
        print("  ВРЕМЯ ВЫПОЛНЕНИЯ")
        print(f"{'=' * 72}")
        header = f"  {'Метод':<15} {'Документов':>10} {'Корпус,с':>10} {'Извлечение,с':>14} {'БД,с':>8}"
        print(header)
        print(f"  {'-' * 67}")
        for name, t in timing.items():
            print(
                f"  {name:<15} {t['docs_ok']:>10} {t['corpus_sec']:>10.2f}"
                f" {t['extract_sec']:>14.2f} {t['db_write_sec']:>8.2f}"
            )


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Извлечение ключевых слов из публикаций в БД",
    )
    p.add_argument(
        "--source", "-s",
        default=None,
        help="Фильтр publications.source (напр. '17k', '480', 'cyberleninka')",
    )
    p.add_argument(
        "--methods", "-m",
        default="all",
        help="Методы через запятую или 'all' (по умолчанию: all)",
    )
    p.add_argument(
        "--top-k", "-k",
        type=int, default=20,
        help="Количество ключевых слов на документ (по умолчанию: 20)",
    )
    p.add_argument(
        "--dsn",
        default=None,
        help="DSN для подключения к БД (по умолчанию из db.py)",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Директория для кэша корпусов TF-IDF/BM25 (по умолчанию: без кэша)",
    )
    p.add_argument(
        "--write-mode", "-w",
        choices=["immediate", "batch"],
        default="batch",
        help=(
            "Режим записи в БД: "
            "'immediate' — сразу после каждого документа (меньше памяти), "
            "'batch' — после обработки всего корпуса (фазы разделены, по умолчанию)"
        ),
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Только замер времени извлечения (без записи в БД, --write-mode игнорируется)",
    )
    p.add_argument(
        "--list-sources",
        action="store_true",
        help="Показать доступные значения source и выйти",
    )
    return p.parse_args()


def main():
    args = parse_args()

    db = Database(args.dsn) if args.dsn else Database()

    # ---- --list-sources ----
    if args.list_sources:
        rows = list_sources(db)
        if not rows:
            print("Таблица publications пуста.")
        else:
            print(f"{'source':<20} {'count':>8}")
            print("-" * 30)
            for r in rows:
                print(f"{str(r['source']):<20} {r['cnt']:>8}")
        db.close()
        return

    # ---- определить методы ----
    if args.methods.strip().lower() == "all":
        methods = ALL_METHODS
    else:
        methods = [m.strip().lower() for m in args.methods.split(",")]
        unknown = set(methods) - set(ALL_METHODS)
        if unknown:
            print(f"Неизвестные методы: {unknown}")
            print(f"Допустимые: {ALL_METHODS}")
            sys.exit(1)

    # ---- загрузить публикации ----
    publications = fetch_publications(db, args.source)
    if not publications:
        print("Нет публикаций для обработки.")
        db.close()
        return

    print(
        f"Публикаций: {len(publications)}"
        + (f"  (source='{args.source}')" if args.source else "  (все)")
    )
    print(f"Методы: {', '.join(methods)}")
    print(f"top_k: {args.top_k}")
    if args.benchmark:
        print("Режим: benchmark (без записи в БД)")
        if args.write_mode != "batch":
            log.warning("--write-mode=%s игнорируется в режиме --benchmark", args.write_mode)
    else:
        print(f"Запись в БД: {args.write_mode}")

    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    # ---- запуск ----
    try:
        run_extraction(
            db, publications, methods, args.top_k, args.source,
            benchmark=args.benchmark,
            cache_dir=cache_dir,
            write_mode=args.write_mode,
        )
    finally:
        db.close()

    print(f"\nГотово.")


if __name__ == "__main__":
    main()
