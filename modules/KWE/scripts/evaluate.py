#!/usr/bin/env python3
"""CLI-оценка методов извлечения против авторских КС (бриф §6).

Данные — из общей БД (наборы терминов готовит /batch или batch_extract.py).

Примеры (из modules/KWE):
    ../../.auref/bin/python scripts/evaluate.py --source 480 --limit 50
    ../../.auref/bin/python scripts/evaluate.py -m dep_tree yake \
        --match partial -k 5 10 20 --export csv markdown latex
"""
import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.evaluation import MatchMode, evaluate_from_db, export_summary  # noqa: E402
from src.evaluation.runner import render_markdown  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="480", help="Фильтр publications.source")
    p.add_argument("--tag", default=None, help="Фильтр publications.tag")
    p.add_argument("--limit", type=int, default=None, help="Первые N публикаций")
    p.add_argument("-m", "--methods", nargs="*", default=None,
                   help="Методы (по умолчанию — все найденные в БД)")
    p.add_argument("--match", default="lemma",
                   choices=[m.value for m in MatchMode], help="Режим совпадения")
    p.add_argument("-k", "--k-values", nargs="*", type=int, default=[5, 10, 20])
    p.add_argument("--export", nargs="*", default=["csv"],
                   choices=["csv", "markdown", "latex"],
                   help="Форматы экспорта таблицы")
    p.add_argument("--dsn", default=None,
                   help="Явный DSN PostgreSQL (уважается строго)")
    args = p.parse_args()

    summary = evaluate_from_db(
        source=args.source, tag=args.tag, limit=args.limit,
        methods=args.methods, match_mode=MatchMode(args.match),
        k_values=args.k_values, dsn=args.dsn,
    )
    print(render_markdown(summary))
    if summary["missing_methods"]:
        print(f"Нет терминов в БД (сначала /batch): {summary['missing_methods']}")
    for path in export_summary(summary, args.export):
        print(f"Сохранено: {path}")


if __name__ == "__main__":
    main()
