"""Контракт API KWE (сервис извлечения ключевых терминов).

Зеркалит KWE/src/types.py (ExtractRequest / KeywordOutput / ExtractionOutput),
вынесено в shared для типизации клиентов и генерации OpenAPI без тяжёлых
зависимостей KWE (stanza и пр.).
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    """POST /extract — запрос извлечения ключевых терминов."""

    text: str = Field(..., description="Текст документа (русский научный текст).")
    doc_id: Optional[str] = Field(None, description="Идентификатор; если нет — сгенерируется.")
    meta: Optional[dict[str, Any]] = Field(None, description="Произвольные метаданные.")
    config_overrides: Optional[dict[str, Any]] = Field(
        None,
        description="Переопределения ExtractionConfig, в т.ч. top_k, dep_max_depth, "
                    "веса признаков, флаги ML/семантического слияния.",
    )


class KeywordOutput(BaseModel):
    """Один ранжированный термин в ответе."""

    surface_form: str
    normalized_surface_form: str
    canonical_lemma_form: list[str]
    tokens: list[dict[str, Any]]
    origin: list[str] = Field(..., description="Происхождение: single/ngram/dep/chunk и т.п.")
    score: float = Field(..., description="Итоговый ранг (многофакторный).")
    features: dict[str, float] = Field(
        ..., description="Покомпонентные признаки: tfidf, c_value, textrank, position.",
    )


class ExtractionOutput(BaseModel):
    """Ответ /extract."""

    doc_id: str
    keywords: list[KeywordOutput]
    processing_meta: dict[str, Any] = Field(
        ..., description="total_candidates, time_seconds и пр.",
    )


class HealthResponse(BaseModel):
    status: str
    service: str = "keyword-extraction"
    models_loaded: bool = True
