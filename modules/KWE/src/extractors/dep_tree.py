"""
Основной метод извлечения: рекурсивный обход дерева синтаксических
зависимостей с многофакторным ранжированием (оригинальный вклад, Глава 4).

Обёртка над существующим `KeywordExtractionService` — логика извлечения
и ранжирования НЕ дублируется и не изменяется (бриф §2).
"""
import uuid
from typing import Callable, Dict, List, Optional, Tuple

from ..kwe_types import Document, ExtractionOutput
from .base import BaseExtractor, ExtractedTerm


class DepTreeExtractor(BaseExtractor):
    name = "dep_tree"
    title = "Обход дерева зависимостей (основной)"
    description = ("Рекурсивный обход дерева синтаксических зависимостей "
                   "(Stanza) от именных вершин с ранжированием кандидатов "
                   "по признакам TF-IDF, C-value, TextRank и позиции.")
    is_default = True
    params_doc = [
        {"name": "*", "type": "object", "default": None,
         "description": "Любые поля ExtractionConfig как переопределения "
                        "на один запрос (см. GET /config): dep_max_depth, "
                        "score_threshold, semantic_merge_threshold, "
                        "use_semantic_merging, weights и т.д."},
    ]

    def __init__(self, service_provider: Callable):
        """
        Args:
            service_provider: callable, возвращающий инициализированный
                KeywordExtractionService (сервис живёт в приложении и
                создаётся один раз на старте).
        """
        self._service_provider = service_provider

    def availability(self) -> Tuple[bool, Optional[str]]:
        return True, None  # ядро сервиса, зависимости обязательны

    def _run(self, text: str, doc_id: Optional[str],
             top_k: Optional[int], params: Optional[Dict]) -> ExtractionOutput:
        overrides = dict(params or {})
        if top_k is not None:
            overrides["top_k"] = top_k
        service = self._service_provider()
        doc = Document(doc_id=doc_id or str(uuid.uuid4()), text=text)
        return service.extract(doc, overrides or None)

    def extract_output(self, text: str, doc_id: Optional[str] = None,
                       top_k: Optional[int] = None,
                       params: Optional[Dict] = None) -> ExtractionOutput:
        # Полный результат сервиса без потерь (tokens, features, origin)
        output = self._run(text, doc_id, top_k, params)
        output.processing_meta.setdefault("method", self.name)
        return output

    def extract(self, text: str, top_k: Optional[int] = None,
                params: Optional[Dict] = None) -> List[ExtractedTerm]:
        output = self._run(text, None, top_k, params)
        return [
            ExtractedTerm(
                term=kw.surface_form,
                # согласованная нормализованная форма (им. падеж); для БД/оценки
                normalized=kw.normalized_surface_form,
                score=kw.score,
                meta={**kw.features, "origin": kw.origin,
                      "lemmas": kw.canonical_lemma_form},
            )
            for kw in output.keywords
        ]
