"""Тесты единого интерфейса методов извлечения (Ф3, бриф §4).

Бейзлайны не требуют Stanza/основного пайплайна — быстрые.
"""
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.extractors import (  # noqa: E402
    DEFAULT_METHOD,
    MethodUnavailableError,
    build_registry,
)

SAMPLE = (
    "Автоматическое реферирование научных публикаций опирается на извлечение "
    "ключевых терминов из дерева синтаксических зависимостей предложения. "
    "Многофакторное ранжирование кандидатов использует признаки TF-IDF, "
    "C-value, TextRank и позиционный признак. Экспериментальная проверка "
    "метода проводилась на корпусе русскоязычных научных статей с авторскими "
    "ключевыми словами. Качество извлечения оценивалось метриками точности "
    "и полноты на верхних позициях ранжированного списка."
)

EXPECTED_METHODS = {"dep_tree", "tfidf", "rake", "yake", "textrank",
                    "spacy", "keybert", "rutermextract"}
# Лёгкие бейзлайны, установленные в venv .auref (решение Gate Ф0)
LOCALLY_AVAILABLE = ["tfidf", "rake", "yake", "textrank", "rutermextract"]


@pytest.fixture(scope="module")
def registry():
    # dep_tree в этих тестах не вызывается — провайдер-заглушка
    return build_registry(lambda: pytest.fail("dep_tree не должен вызываться"))


def test_registry_complete(registry):
    assert set(registry) == EXPECTED_METHODS
    assert DEFAULT_METHOD == "dep_tree"
    assert registry["dep_tree"].is_default is True
    assert sum(e.is_default for e in registry.values()) == 1


def test_methods_info_shape(registry):
    for extractor in registry.values():
        info = extractor.info()
        assert info["name"] == extractor.name
        assert isinstance(info["available"], bool)
        if not info["available"]:
            assert info["unavailable_reason"], \
                f"{extractor.name}: нет причины недоступности"


@pytest.mark.parametrize("method", LOCALLY_AVAILABLE)
def test_baseline_extracts(registry, method):
    extractor = registry[method]
    ok, reason = extractor.availability()
    assert ok, f"{method} должен быть доступен локально: {reason}"

    terms = extractor.extract(SAMPLE, top_k=5)
    assert 0 < len(terms) <= 5, f"{method}: пустой результат"
    scores = [t.score for t in terms]
    assert scores == sorted(scores, reverse=True), f"{method}: не отсортировано"
    for t in terms:
        assert 0.0 <= t.score <= 1.0, f"{method}: score вне [0,1]"
        assert t.term.strip(), f"{method}: пустой термин"
        assert t.normalized.strip(), f"{method}: пустая нормализованная форма"


@pytest.mark.parametrize("method", LOCALLY_AVAILABLE)
def test_unified_output_format(registry, method):
    """Единый формат ExtractionOutput у всех методов (бриф §4)."""
    output = registry[method].extract_output(SAMPLE, doc_id="t1", top_k=3)
    assert output.doc_id == "t1"
    assert output.processing_meta["method"] == method
    assert len(output.keywords) <= 3
    for kw in output.keywords:
        assert kw.surface_form
        assert kw.canonical_lemma_form
        assert kw.origin == [method]


def test_unavailable_method_clear_error(registry):
    """Недоступный метод — понятная ошибка, не падение (бриф §4)."""
    unavailable = [e for e in registry.values() if not e.availability()[0]]
    if not unavailable:
        pytest.skip("все методы доступны в этом окружении")
    extractor = unavailable[0]
    with pytest.raises(MethodUnavailableError, match=extractor.name):
        extractor.extract(SAMPLE)


def test_default_top_k(registry):
    terms = registry["yake"].extract(SAMPLE)  # top_k не задан
    assert len(terms) <= 20


def test_empty_text(registry):
    for method in LOCALLY_AVAILABLE:
        assert registry[method].extract("  ") == []
