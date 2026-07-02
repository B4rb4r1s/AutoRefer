"""
Единый интерфейс методов извлечения ключевых терминов (бриф §4).

Каждый метод: текст + параметры -> ранжированный список терминов в едином
формате `ExtractedTerm` (термин, нормализованная форма, оценка, мета).
Оценки нормированы в [0, 1], выше — важнее.

Зависимости методов загружаются лениво; при недоступности метод остаётся
в реестре с `available == False` и понятной причиной (не падение сервиса).
"""
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from ..kwe_types import ExtractionOutput, KeywordOutput
from ..utils.logging import get_logger

logger = get_logger(__name__)


class MethodUnavailableError(RuntimeError):
    """Метод есть в реестре, но его зависимость недоступна."""


@dataclass
class ExtractedTerm:
    """Единый формат результата любого метода извлечения."""
    term: str                 # термин, как извлечён методом
    normalized: str           # нормализованная (лемматизированная) форма
    score: float              # оценка метода в [0, 1], выше — важнее
    meta: Dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=65536)
def _lemma(word: str) -> str:
    return _morph().parse(word)[0].normal_form


_WORD_RE = re.compile(r'[а-яёa-z0-9-]+')


def lemmatize_phrase(phrase: str) -> str:
    """Пословная лемматизация фразы (pymorphy3) для нормализованной формы."""
    words = _WORD_RE.findall(phrase.lower())
    return ' '.join(_lemma(w) for w in words) if words else phrase.lower()


# Общий список русских стоп-слов бейзлайнов (перенесён из KWE-evaluation)
RU_STOPWORDS = {
    'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
    'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
    'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы',
    'вы', 'я', 'ты', 'был', 'была', 'были', 'быть', 'есть', 'будет',
    'который', 'которая', 'которые', 'также', 'между', 'через', 'после',
    'до', 'над', 'под', 'только', 'более', 'менее', 'очень', 'уже',
    'ещё', 'когда', 'если', 'чтобы', 'хотя', 'всего', 'всех', 'все',
    'этот', 'эта', 'эти', 'того', 'той', 'тех', 'такой', 'такая', 'такие',
    'свой', 'своя', 'свои', 'наш', 'наша', 'наши', 'ваш', 'ваша', 'ваши',
}

DEFAULT_TOP_K = 20  # дефолт для бейзлайнов, если top_k не задан


class BaseExtractor(ABC):
    """
    Базовый класс метода извлечения.

    Атрибуты класса:
        name        — идентификатор метода (параметр `method` в API);
        title       — человекочитаемое название;
        description — краткое описание алгоритма;
        params_doc  — список параметров метода для GET /methods:
                      [{name, type, default, description}];
        is_default  — метод по умолчанию (dep_tree).
    """

    name: str = "base"
    title: str = ""
    description: str = ""
    params_doc: List[Dict] = []
    is_default: bool = False

    def availability(self) -> Tuple[bool, Optional[str]]:
        """(доступен ли метод, причина недоступности или None)."""
        return True, None

    def ensure_available(self) -> None:
        ok, reason = self.availability()
        if not ok:
            raise MethodUnavailableError(
                f"Метод '{self.name}' недоступен: {reason}")

    @abstractmethod
    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        """Извлечь термины; список отсортирован по убыванию score."""

    def extract_output(self, text: str, doc_id: Optional[str] = None,
                       top_k: Optional[int] = None,
                       params: Optional[Dict] = None) -> ExtractionOutput:
        """
        Результат в формате API (`ExtractionOutput`) — единый для всех
        методов. Основной метод (dep_tree) переопределяет и отдаёт свой
        полный результат без потерь.
        """
        start = time.time()
        terms = self.extract(text, top_k=top_k, params=params)
        keywords = [
            KeywordOutput(
                surface_form=t.term,
                normalized_surface_form=t.term,
                canonical_lemma_form=t.normalized.split(),
                tokens=[],
                origin=[self.name],
                score=t.score,
                features={k: v for k, v in t.meta.items()
                          if isinstance(v, (int, float))},
            )
            for t in terms
        ]
        return ExtractionOutput(
            doc_id=doc_id or str(uuid.uuid4()),
            keywords=keywords,
            processing_meta={
                "time_seconds": round(time.time() - start, 3),
                "total_candidates": len(keywords),
                "method": self.name,
            },
        )

    def info(self) -> Dict:
        """Описание метода для GET /methods."""
        ok, reason = self.availability()
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "available": ok,
            "unavailable_reason": reason,
            "default": self.is_default,
            "params": self.params_doc,
        }
