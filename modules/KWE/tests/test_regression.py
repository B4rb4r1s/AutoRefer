"""Регрессионный тест основного метода KWE (Ф0, бриф §2).

Фиксирует текущее поведение извлечения: эталонный вход ->
ожидаемый ранжированный список терминов (term, score). Должен быть
зелёным до и после любого рефактора ядра.

Запуск (из modules/KWE, venv .auref):
    ../../.auref/bin/python -m pytest tests -q          # оба теста (~4 мин: stanza + fastText)
    ../../.auref/bin/python -m pytest tests -q -k core  # только быстрое ядро без слияния
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
MODULE_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(MODULE_ROOT))
os.chdir(MODULE_ROOT)  # сервис использует относительные пути ./MODELS

from src.config import ExtractionConfig  # noqa: E402
from src.service import KeywordExtractionService  # noqa: E402
from src.kwe_types import Document  # noqa: E402

INPUT = TESTS_DIR / "regression_input.txt"
FIXTURES = TESTS_DIR / "fixtures"

FASTTEXT_MODEL = MODULE_ROOT / "MODELS" / "cc.ru.300.bin"


@pytest.fixture(scope="module")
def service():
    # Один экземпляр на модуль: инициализация Stanza дорогая (~30 с)
    return KeywordExtractionService(ExtractionConfig())


def run_against_fixture(service: KeywordExtractionService, fixture_name: str):
    fixture = json.loads((FIXTURES / fixture_name).read_text(encoding="utf-8"))
    text = INPUT.read_text(encoding="utf-8")

    out = service.extract(Document(doc_id="regression", text=text),
                          dict(fixture["config_overrides"]))
    got = [
        {"term": kw.normalized_surface_form, "score": round(kw.score, 4)}
        for kw in out.keywords
    ]
    assert got == fixture["keywords"]


def test_regression_core(service):
    """Ядро (обход дерева + 4-признаковое ранжирование), слияние ВЫКЛ."""
    run_against_fixture(service, "regression_core.json")


def test_regression_semantic_merge(service):
    """Полный дефолтный конфиг: семантическое слияние fastText, порог 0.95."""
    if importlib.util.find_spec("fasttext") is None:
        pytest.skip("пакет fasttext недоступен")
    if not FASTTEXT_MODEL.exists():
        pytest.skip(f"нет модели {FASTTEXT_MODEL.name}")
    run_against_fixture(service, "regression_semantic_merge.json")
