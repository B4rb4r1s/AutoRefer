"""
Реестр методов извлечения (бриф §4).

Метод выбирается параметром `method` в API; основной — dep_tree.
Недоступные методы остаются в реестре с причиной (GET /methods).
"""
from typing import Callable, Dict

from .base import BaseExtractor, ExtractedTerm, MethodUnavailableError
from .dep_tree import DepTreeExtractor
from .baselines import (
    KeyBERTExtractor,
    RakeExtractor,
    RuTermExtractExtractor,
    SpacyExtractor,
    TextRankExtractor,
    TfidfExtractor,
    YakeExtractor,
)

__all__ = [
    "BaseExtractor",
    "ExtractedTerm",
    "MethodUnavailableError",
    "DepTreeExtractor",
    "build_registry",
    "DEFAULT_METHOD",
]

DEFAULT_METHOD = DepTreeExtractor.name


def build_registry(service_provider: Callable) -> Dict[str, BaseExtractor]:
    """
    Собрать реестр методов.

    Args:
        service_provider: callable -> KeywordExtractionService для
            основного метода (dep_tree).
    """
    extractors = [
        DepTreeExtractor(service_provider),
        TfidfExtractor(),
        RakeExtractor(),
        YakeExtractor(),
        TextRankExtractor(),
        SpacyExtractor(),
        KeyBERTExtractor(),
        RuTermExtractExtractor(),
    ]
    return {e.name: e for e in extractors}
