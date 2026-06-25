"""Манифест эксперимента и пресеты E1–E5 (контракт для Фазы 3).

Определяет факторы/уровни и режимы E1–E5 как единый типизированный контракт.
Факторный раннер (Фаза 3) строит декартово произведение факторов поверх этой
схемы. Здесь же — маппинг E1–E5 на исторические имена файлов результатов.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class KeywordSource(str, Enum):
    """Источник ключевых терминов для KGS."""

    KWE = "kwe"                  # предложенный метод (4-признаковый KWE)
    TEXTRANK = "textrank"
    RUTERMEXTRACT = "rutermextract"
    SPACY = "spacy"
    TFIDF = "tfidf"
    NONE = "none"               # без ключевых терминов


class ExperimentMode(str, Enum):
    """Режимы E1–E5 (комбинации КС=ключевые слова, ОС=обратная связь, ревизия)."""

    E1 = "E1"  # без КС, без ОС (базовый/экстрактивный)
    E2 = "E2"  # с КС, без ОС
    E3 = "E3"  # без КС, с ОС
    E4 = "E4"  # с КС, с ОС (итеративный, Алгоритм 2.1)
    E5 = "E5"  # с КС, с ОС, с ревизией (передача предыдущего реферата)


class DecodingParams(BaseModel):
    max_new_tokens: int = 1000
    min_new_tokens: int = 50
    temperature: float = 0.3
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_beams: int = 1


class ExperimentManifest(BaseModel):
    """Полный манифест одного фактора-набора (до декартова раскрытия раннером).

    Списочные поля задают УРОВНИ фактора — раннер строит их произведение.
    Скалярные поля — общие параметры прогона.
    """

    name: str = Field(..., description="Человекочитаемое имя набора прогонов.")
    mode: Optional[ExperimentMode] = Field(
        None, description="Один пресет E1–E5 (удобный shortcut). Для нескольких — `modes`.",
    )

    # ── Факторы (уровни) ──────────────────────────────────────────────
    # `modes` — главный фактор Главы 4: список пресетов E1–E5. Раннер для каждого
    # берёт (use_keywords, feedback, revision) из PRESET_DEFAULTS. Если пусто —
    # используется `mode` (один) либо явные feedback/revision как фактор-уровни.
    modes: list[ExperimentMode] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list, description="LLM ≤11B: Qwen2.5/Qwen3/GigaChat3/YandexGPT.")
    keyword_sources: list[KeywordSource] = Field(default_factory=list)
    feedback: list[bool] = Field(default_factory=lambda: [False])
    revision: list[bool] = Field(default_factory=lambda: [False])
    kwe_configs: list[dict[str, Any]] = Field(default_factory=lambda: [{}])

    # ── Параметры прогона (скаляры) ───────────────────────────────────
    theta_0: Optional[dict[str, Any]] = None
    t_max: int = 5
    decoding: DecodingParams = Field(default_factory=DecodingParams)
    calibration_profile_id: Optional[str] = Field(None, description="Имя профиля в KGS/calibration.")
    corpus_tag: str = Field("480", description="Тэг корпуса в БД (официальный — '480').")
    corpus_subset: Optional[list[int]] = Field(None, description="Подвыборка doc_id (None=весь тэг).")
    seed: int = 42
    dummy: bool = Field(False, description="Dummy/CPU-режим для валидации без GPU.")


# ── Пресеты E1–E5: значения факторов feedback/revision/КС ────────────────────
# (модели и источники КС задаются пользователем поверх пресета).
PRESET_DEFAULTS: dict[ExperimentMode, dict[str, Any]] = {
    ExperimentMode.E1: {"use_keywords": False, "feedback": False, "revision": False},
    ExperimentMode.E2: {"use_keywords": True,  "feedback": False, "revision": False},
    ExperimentMode.E3: {"use_keywords": False, "feedback": True,  "revision": False},
    ExperimentMode.E4: {"use_keywords": True,  "feedback": True,  "revision": False},
    ExperimentMode.E5: {"use_keywords": True,  "feedback": True,  "revision": True},
}

# Маппинг E-режимов на исторические имена файлов результатов (KGS/results/**).
# Нужен для совместимости со старыми прогонами и регенерацией Главы 4.
HISTORICAL_NAME_PATTERNS: dict[ExperimentMode, list[str]] = {
    ExperimentMode.E2: ["metrics_e2*", "pilot_E2*", "smoke_E2*"],
    ExperimentMode.E3: ["metrics_e3*", "pilot_E3*", "smoke_E3*"],
    ExperimentMode.E4: ["metrics_e4*", "metrics_e24*", "pilot_E4*", "smoke_E4*"],
    ExperimentMode.E5: ["metrics_e4-rev_safe*", "pilot_E4-rev_safe*", "smoke_E4-rev*"],
}
