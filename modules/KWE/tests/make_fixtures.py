#!/usr/bin/env python3
"""Генерация эталонных фикстур регрессионного теста KWE (Ф0).

Фиксирует ТЕКУЩЕЕ поведение основного метода (обход дерева зависимостей):
эталонный вход -> ранжированный список терминов. Перезапускать ТОЛЬКО при
осознанном изменении канонического поведения (с согласованием).

Запуск (из modules/KWE, venv .auref):
    ../../.auref/bin/python tests/make_fixtures.py               # core (без слияния)
    ../../.auref/bin/python tests/make_fixtures.py --with-merge  # + слияние fastText (~2 мин)
"""
import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
MODULE_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(MODULE_ROOT))
os.chdir(MODULE_ROOT)  # сервис использует относительные пути ./MODELS

from src.config import ExtractionConfig  # noqa: E402
from src.service import KeywordExtractionService  # noqa: E402
from src.kwe_types import Document  # noqa: E402

INPUT = TESTS_DIR / "regression_input.txt"
FIXTURES = TESTS_DIR / "fixtures"

# core: ядро без семантического слияния — быстрый детерминированный прогон
CORE_OVERRIDES = {"use_semantic_merging": False, "top_k": 20}
# merge: полный дефолтный конфиг (слияние fastText ВКЛ, порог 0.95)
MERGE_OVERRIDES = {"top_k": 20}


def build_fixture(service: KeywordExtractionService, overrides: dict) -> dict:
    text = INPUT.read_text(encoding="utf-8")
    out = service.extract(Document(doc_id="regression", text=text), dict(overrides))
    return {
        "created": date.today().isoformat(),
        "input_file": INPUT.name,
        "config_overrides": overrides,
        "keywords": [
            {"term": kw.normalized_surface_form, "score": round(kw.score, 4)}
            for kw in out.keywords
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-merge", action="store_true",
                        help="дополнительно сгенерировать фикстуру со слиянием fastText")
    args = parser.parse_args()

    FIXTURES.mkdir(exist_ok=True)
    service = KeywordExtractionService(ExtractionConfig())

    targets = [("regression_core.json", CORE_OVERRIDES)]
    if args.with_merge:
        targets.append(("regression_semantic_merge.json", MERGE_OVERRIDES))

    for name, overrides in targets:
        fixture = build_fixture(service, overrides)
        path = FIXTURES / name
        path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        print(f"OK {path.relative_to(MODULE_ROOT)}: {len(fixture['keywords'])} терминов")


if __name__ == "__main__":
    main()
