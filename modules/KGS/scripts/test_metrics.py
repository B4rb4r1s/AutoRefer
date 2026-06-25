#!/usr/bin/env python3
"""
test_metrics.py — Тестовый прогон метрик на 5 примерах из БД (без записи).

Читает публикации с авторскими и машинными рефератами,
считает все метрики и выводит результаты на экран.

Пример:
    python test_metrics.py --config config.yaml --source 480
    python test_metrics.py --config config.yaml --source 480 \
        --model-name "Qwen/Qwen2.5-7B-Instruct" --model-version "no_keywords"
    python test_metrics.py --config config.yaml --source 480 --n 3 \
        --metrics ROUGE-1 ROUGE-L BLEU METEOR
"""

import argparse
import logging
import os
import sys

_hf_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hf_cache")
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault("HF_HUB_CACHE", _hf_cache)
os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)

from src.config import load_config, parse_overrides
from src.db_reader import KGSDatabase
from src.metrics import available_metrics, compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

SEP = "=" * 80


def main():
    parser = argparse.ArgumentParser(
        description="Тестовый прогон метрик (без записи в БД)",
    )
    parser.add_argument("--config", required=True, help="Путь к YAML конфигу")
    parser.add_argument("--source", default=None, help="Фильтр по source")
    parser.add_argument("--n", type=int, default=5, help="Количество примеров (по умолчанию 5)")
    parser.add_argument("--model-name", default=None, help="Фильтр по имени модели")
    parser.add_argument("--model-version", default=None, help="Фильтр по версии модели")
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="Список метрик (по умолчанию — все)")
    parser.add_argument("--set", nargs="*", default=[], help="Override: key=value")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    metric_names = args.metrics
    if metric_names:
        all_available = available_metrics()
        unknown = [m for m in metric_names if m not in all_available]
        if unknown:
            print(f"Неизвестные метрики: {', '.join(unknown)}")
            print(f"Доступные: {', '.join(all_available)}")
            sys.exit(1)

    db = KGSDatabase(cfg.database.dsn)

    print(f"\n{SEP}")
    print(f"  Тестовый прогон метрик ({args.n} примеров)")
    print(f"  Метрики: {', '.join(metric_names) if metric_names else 'все'}")
    print(f"  Модель: {args.model_name or '*'} / {args.model_version or '*'}")
    print(SEP)

    found = 0

    for pub in db.iter_publications(source=args.source):
        if found >= args.n:
            break

        pub_id = pub["id"]
        text = db.get_text(pub)
        if not text or len(text.strip()) < 100:
            continue

        # Авторский реферат
        author_abstracts = db.db.get_abstracts(pub_id, abstract_type="author")
        author_abs = author_abstracts[0] if author_abstracts else None

        # Машинные рефераты
        machine_abstracts = db.db.get_abstracts(pub_id, abstract_type="machine")
        if args.model_name:
            machine_abstracts = [a for a in machine_abstracts if a.get("model_name") == args.model_name]
        if args.model_version:
            machine_abstracts = [a for a in machine_abstracts if a.get("model_version") == args.model_version]

        if not machine_abstracts:
            continue

        found += 1
        title = pub.get("title", "Без заголовка")

        print(f"\n{'─' * 80}")
        print(f"  [{found}/{args.n}] pub_id={pub_id}")
        print(f"  Заголовок: {title[:100]}")
        print(f"  Текст: {len(text)} сим. / {len(text.split())} слов")

        if author_abs:
            print(f"  Авторский реферат: {len(author_abs['text'])} сим.")
        else:
            print(f"  Авторский реферат: НЕТ")

        for machine_abs in machine_abstracts:
            model_info = f"{machine_abs.get('model_name', '?')} / {machine_abs.get('model_version', '?')}"
            print(f"\n  Машинный реферат (abs_id={machine_abs['id']}, {model_info}):")
            print(f"  {machine_abs['text'][:200]}...")

            # ── Пара 1: text_vs_machine ─────────────────────
            print(f"\n  >>> text_vs_machine:")
            metrics = compute_metrics(text, machine_abs["text"], metric_names)
            for m in metrics:
                print(f"      {m.name:30s} {m.value:.4f}")

            # ── Пара 2: text_vs_author ──────────────────────
            if author_abs:
                print(f"\n  >>> text_vs_author:")
                metrics = compute_metrics(text, author_abs["text"], metric_names)
                for m in metrics:
                    print(f"      {m.name:30s} {m.value:.4f}")

                # ── Пара 3: author_vs_machine ───────────────
                print(f"\n  >>> author_vs_machine:")
                metrics = compute_metrics(author_abs["text"], machine_abs["text"], metric_names)
                for m in metrics:
                    print(f"      {m.name:30s} {m.value:.4f}")

    print(f"\n{SEP}")
    if found == 0:
        print("  Не найдено публикаций с машинными рефератами для заданных фильтров.")
        print(f"  Подсказка: сначала запустите generate.py для генерации рефератов.")
    else:
        print(f"  Обработано: {found} публикаций")
    print(f"{SEP}\n")

    db.close()


if __name__ == "__main__":
    main()
