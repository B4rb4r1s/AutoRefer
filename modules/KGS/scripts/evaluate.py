#!/usr/bin/env python3
"""
evaluate.py — Расчёт метрик для рефератов из БД.

Сравнивает три пары текстов:
  1. Оригинал vs Авторский реферат   (text_vs_author)
  2. Оригинал vs Машинный реферат    (text_vs_machine)
  3. Авторский vs Машинный реферат   (author_vs_machine)

Примеры:
    # Все метрики для модели Qwen/Qwen2.5-7B-Instruct (version=author):
    python evaluate.py --config config.yaml --source 480

    # Только ROUGE и BERTScore:
    python evaluate.py --config config.yaml --source 480 \
        --metrics ROUGE-1 ROUGE-2 ROUGE-L BERTScore

    # Для конкретной модели+версии:
    python evaluate.py --config config.yaml --source 480 \
        --model-name "Qwen/Qwen2.5-7B-Instruct" --model-version "extracted:TF-IDF"

    # Список доступных моделей/версий и метрик:
    python evaluate.py --config config.yaml --list-models
    python evaluate.py --config config.yaml --list-metrics
"""

import argparse
import json
import logging
import os
import sys

_hf_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hf_cache")
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault("HF_HUB_CACHE", _hf_cache)
os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)

from tqdm import tqdm

from src.config import load_config, parse_overrides
from src.db_reader import KGSDatabase
from src.metrics import available_metrics, compute_metrics, expanded_metric_names

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _list_models(db: KGSDatabase):
    """Выводит список моделей и версий с количеством рефератов."""
    with db.db.cursor(commit=False) as cur:
        cur.execute("""
            SELECT m.id, m.name, m.version,
                   count(a.id) AS abstract_count
            FROM models m
            LEFT JOIN abstracts a ON a.model_id = m.id
                                  AND a.abstract_type = 'machine'
            GROUP BY m.id, m.name, m.version
            ORDER BY m.name, m.version
        """)
        rows = cur.fetchall()

    if not rows:
        print("Моделей не найдено.")
        return

    print(f"\n{'ID':<5} {'Модель':<45} {'Версия':<25} {'Рефератов'}")
    print("-" * 85)
    for r in rows:
        print(f"{r['id']:<5} {r['name']:<45} {r['version'] or '-':<25} {r['abstract_count']}")
    print()


def _list_metrics():
    """Выводит список доступных метрик."""
    metrics = available_metrics()
    print(f"\nДоступные метрики ({len(metrics)}):")
    for m in metrics:
        print(f"  - {m}")
    print()


def _ask_overwrite_metrics(pub_id: int, existing_count: int) -> str:
    """Спрашивает, перезаписать ли существующие метрики."""
    
    return "overwrite_all"
    # while True:
    #     answer = input(
    #         f"\n  Публикация {pub_id}: найдено {existing_count} метрик(и) "
    #         f"для этой пары.\n"
    #         f"  [o]verwrite / [s]kip / overwrite [a]ll / skip a[l]l? "
    #     ).strip().lower()
    #     if answer in ("o", "overwrite"):
    #         return "overwrite"
    #     if answer in ("s", "skip"):
    #         return "skip"
    #     if answer in ("a", "overwrite_all"):
    #         return "overwrite_all"
    #     if answer in ("l", "skip_all"):
    #         return "skip_all"
    #     print("  Введите o/s/a/l")


def _get_machine_abstracts(db: KGSDatabase, publication_id: int,
                           model_name: str = None, model_version: str = None) -> list[dict]:
    """Возвращает машинные рефераты с фильтрацией по модели."""
    abstracts = db.db.get_abstracts(publication_id, abstract_type="machine")
    if model_name:
        abstracts = [a for a in abstracts if a.get("model_name") == model_name]
    if model_version:
        abstracts = [a for a in abstracts if a.get("model_version") == model_version]
    return abstracts


def _get_author_abstract(db: KGSDatabase, publication_id: int) -> dict | None:
    """Возвращает авторский реферат."""
    abstracts = db.db.get_abstracts(publication_id, abstract_type="author")
    return abstracts[0] if abstracts else None


def _check_existing_metrics(db: KGSDatabase, publication_id: int,
                            abstract_id: int, comparison_type: str,
                            compared_with_abstract_id: int | None,
                            metric_names: list[str] | None = None) -> list[dict]:
    """Проверяет существующие метрики для данной пары.

    Если передан metric_names — фильтрует по конкретным именам метрик
    (то есть «уже посчитано» означает, что в БД лежат именно те метрики,
    которые мы собираемся пересчитывать сейчас, а не любые другие).
    """
    all_metrics = db.db.get_metrics(publication_id, comparison_type)
    filtered = [
        m for m in all_metrics
        if m["abstract_id"] == abstract_id
        and m.get("compared_with_abstract_id") == compared_with_abstract_id
    ]
    if metric_names is not None:
        wanted = set(metric_names)
        filtered = [m for m in filtered if m["metric_name"] in wanted]
    return filtered


def main():
    parser = argparse.ArgumentParser(
        description="KGS: расчёт метрик для рефератов",
    )
    parser.add_argument("--config", required=True, help="Путь к YAML конфигу")
    parser.add_argument("--source", default=None, help="Фильтр по полю source")
    parser.add_argument("--tag", default=None, help="Фильтр по тегу")
    parser.add_argument("--n", type=int, default=None, help="Максимум публикаций")
    parser.add_argument("--model-name", default=None,
                        help="Имя модели для расчёта метрик")
    parser.add_argument("--model-version", default=None,
                        help="Версия модели (no_keywords, author, extracted:TF-IDF, ...)")
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="Список метрик (по умолчанию — все)")
    parser.add_argument("--output", default=None,
                        help="Сохранить результаты в JSON")
    parser.add_argument("--list-models", action="store_true",
                        help="Показать список моделей и выйти")
    parser.add_argument("--list-metrics", action="store_true",
                        help="Показать список доступных метрик и выйти")
    parser.add_argument("--set", nargs="*", default=[],
                        help="Override параметров: key=value")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    db = KGSDatabase(cfg.database.dsn)

    # ── Информационные команды ──────────────────────────────────
    if args.list_models:
        _list_models(db)
        db.close()
        return

    if args.list_metrics:
        _list_metrics()
        db.close()
        return

    # ── Валидация ───────────────────────────────────────────────
    metric_names = args.metrics
    if metric_names:
        all_available = available_metrics()
        unknown = [m for m in metric_names if m not in all_available]
        if unknown:
            logger.error("Неизвестные метрики: %s", ", ".join(unknown))
            logger.info("Доступные: %s", ", ".join(all_available))
            db.close()
            sys.exit(1)

    # Реальные имена метрик, которые будут записаны в БД
    # (например, "ROUGE-1" разворачивается в ROUGE-1-P / -R / -F1).
    expected_metric_names = expanded_metric_names(metric_names)

    logger.info("=== KGS Evaluate ===")
    logger.info("Фильтр: source=%s, tag=%s", args.source, args.tag)
    logger.info("Модель: %s / %s", args.model_name or "*", args.model_version or "*")
    logger.info("Метрики: %s", ", ".join(metric_names) if metric_names else "все")
    logger.info("Имена в БД: %s", ", ".join(expected_metric_names))

    # ── Обработка публикаций ────────────────────────────────────
    total = db.count_publications(source=args.source, tag=args.tag)
    if args.n:
        total = min(total, args.n)

    if total == 0:
        logger.warning("Нет публикаций для обработки.")
        db.close()
        return

    results = []
    processed = 0
    skipped = 0
    global_action = None

    pubs_iter = db.iter_publications(source=args.source, tag=args.tag)

    for pub in tqdm(pubs_iter, total=total, desc="Расчёт метрик"):
        if args.n and processed >= args.n:
            break

        pub_id = pub["id"]
        text = db.get_text(pub)

        if not text or len(text.strip()) < 100:
            continue

        author_abs = _get_author_abstract(db, pub_id)
        machine_abstracts = _get_machine_abstracts(
            db, pub_id, args.model_name, args.model_version,
        )

        if not machine_abstracts:
            continue

        pub_results = {"publication_id": pub_id, "title": pub.get("title", ""), "pairs": []}

        for machine_abs in machine_abstracts:
            # ── Пара 1: text_vs_machine ─────────────────────────
            existing = _check_existing_metrics(
                db, pub_id, machine_abs["id"], "text_vs_machine", None,
                metric_names=expected_metric_names,
            )
            skip_text_vs_machine = False

            if existing and global_action not in ("overwrite_all", "skip_all"):
                action = _ask_overwrite_metrics(pub_id, len(existing))
                if action == "skip":
                    skip_text_vs_machine = True
                elif action == "skip_all":
                    global_action = "skip_all"
                    skip_text_vs_machine = True
                elif action == "overwrite_all":
                    global_action = "overwrite_all"
            elif existing and global_action == "skip_all":
                skip_text_vs_machine = True

            if not skip_text_vs_machine:
                metrics = compute_metrics(text, machine_abs["text"], metric_names)
                for m in metrics:
                    db.db.add_metric(
                        publication_id=pub_id,
                        abstract_id=machine_abs["id"],
                        comparison_type="text_vs_machine",
                        metric_name=m.name,
                        metric_value=m.value,
                    )
                pair_entry = {
                    "comparison": "text_vs_machine",
                    "abstract_id": machine_abs["id"],
                    "model": machine_abs.get("model_name", ""),
                    "version": machine_abs.get("model_version", ""),
                    "metrics": {m.name: m.value for m in metrics},
                }
                pub_results["pairs"].append(pair_entry)

                logger.info(
                    "pub=%d text_vs_machine (abs=%d): %s",
                    pub_id, machine_abs["id"],
                    ", ".join(f"{m.name}={m.value:.4f}" for m in metrics[:4]),
                )

            # ── Пара 2: text_vs_author ──────────────────────────
            if author_abs:
                # Считаем text_vs_author один раз (не зависит от machine_abs)
                if machine_abs == machine_abstracts[0]:
                    existing_auth = _check_existing_metrics(
                        db, pub_id, author_abs["id"], "text_vs_author", None,
                        metric_names=expected_metric_names,
                    )
                    skip_auth = False
                    if existing_auth and global_action == "skip_all":
                        skip_auth = True
                    elif existing_auth and global_action != "overwrite_all":
                        action = _ask_overwrite_metrics(pub_id, len(existing_auth))
                        if action in ("skip", "skip_all"):
                            skip_auth = True
                            if action == "skip_all":
                                global_action = "skip_all"
                        elif action == "overwrite_all":
                            global_action = "overwrite_all"

                    if not skip_auth:
                        metrics = compute_metrics(text, author_abs["text"], metric_names)
                        for m in metrics:
                            db.db.add_metric(
                                publication_id=pub_id,
                                abstract_id=author_abs["id"],
                                comparison_type="text_vs_author",
                                metric_name=m.name,
                                metric_value=m.value,
                            )
                        pub_results["pairs"].append({
                            "comparison": "text_vs_author",
                            "abstract_id": author_abs["id"],
                            "metrics": {m.name: m.value for m in metrics},
                        })

                # ── Пара 3: author_vs_machine ───────────────────
                existing_avm = _check_existing_metrics(
                    db, pub_id, author_abs["id"], "author_vs_machine",
                    machine_abs["id"],
                    metric_names=expected_metric_names,
                )
                skip_avm = False
                if existing_avm and global_action == "skip_all":
                    skip_avm = True
                elif existing_avm and global_action != "overwrite_all":
                    action = _ask_overwrite_metrics(pub_id, len(existing_avm))
                    if action in ("skip", "skip_all"):
                        skip_avm = True
                        if action == "skip_all":
                            global_action = "skip_all"
                    elif action == "overwrite_all":
                        global_action = "overwrite_all"

                if not skip_avm:
                    metrics = compute_metrics(
                        author_abs["text"], machine_abs["text"], metric_names,
                    )
                    for m in metrics:
                        db.db.add_metric(
                            publication_id=pub_id,
                            abstract_id=author_abs["id"],
                            comparison_type="author_vs_machine",
                            metric_name=m.name,
                            metric_value=m.value,
                            compared_with_abstract_id=machine_abs["id"],
                        )
                    pub_results["pairs"].append({
                        "comparison": "author_vs_machine",
                        "author_abstract_id": author_abs["id"],
                        "machine_abstract_id": machine_abs["id"],
                        "model": machine_abs.get("model_name", ""),
                        "version": machine_abs.get("model_version", ""),
                        "metrics": {m.name: m.value for m in metrics},
                    })

                    logger.info(
                        "pub=%d author_vs_machine (auth=%d, mach=%d): %s",
                        pub_id, author_abs["id"], machine_abs["id"],
                        ", ".join(f"{m.name}={m.value:.4f}" for m in metrics[:4]),
                    )

        if pub_results["pairs"]:
            results.append(pub_results)
            processed += 1

    # ── Итоги ───────────────────────────────────────────────────
    logger.info("=== Готово: обработано %d публикаций ===", processed)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Результаты сохранены: %s", args.output)

    db.close()


if __name__ == "__main__":
    main()
