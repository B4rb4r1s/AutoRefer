"""Схема калибровочного профиля (единый контракт).

Зеркалит сериализуемые поля KGS/src/diagnostics.CalibrationParams (то, что
пишется в KGS/calibration/*.json), но как декларативную pydantic-схему для
валидации/документации/OpenAPI. НЕ дублирует вычислительную логику — она
остаётся в diagnostics.py (единый источник истины для расчётов).

Назначение:
  * fail-fast валидация профиля в одном месте (метрическая конвенция, режим
    классификации, пороги kernel-режима);
  * запись/проверка имени энкодера BERTScore (Ф2.3) — новое опциональное поле
    `encoder` (в старых профилях отсутствует → None, обратная совместимость).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

LexMode = Literal["rouge1", "rougeL"]
RougeMeasure = Literal["p", "r", "f"]
CompressionUnit = Literal["chars", "words"]
QInfMode = Literal["symmetric", "asymmetric"]
ClassificationMode = Literal["tau_zscore", "kernel"]


class CalibrationProfile(BaseModel):
    """Параметры референсного распределения (μ^OA, σ^OA) + конвенция метрик."""

    # μ/σ по трём осям
    mu_lex: float = 0.0
    sigma_lex: float = 1.0
    mu_sem: float = 0.0
    sigma_sem: float = 1.0
    mu_comp: float = 0.0
    sigma_comp: float = 1.0

    # Границы R* (z-перцентили)
    tau_lex_lo: float = -1.5
    tau_lex_hi: float = 1.5
    tau_sem_lo: float = -1.5
    tau_sem_hi: float = 1.5
    tau_comp: float = 2.0
    tau_comp_lo: float = -2.0
    tau_comp_hi: float = 2.0

    # Режим Q_inf (== Q) и порог раннего останова
    q_inf_mode: QInfMode = "asymmetric"
    q_inf_early_stop: float = 0.85

    # Метаданные калибровки
    corpus_size: int = 0
    calibration_method: str = ""
    fold_index: Optional[int] = None
    outlier_doc_ids: list[int] = Field(default_factory=list)
    n_outliers: int = 0
    normality_pvalues: dict[str, float] = Field(default_factory=dict)

    # Метрическая конвенция (обязательна — fail-fast в diagnostics.load)
    lex_mode: LexMode
    rouge_measure: RougeMeasure
    compression_unit: CompressionUnit
    lemmatize: bool

    # Энкодер BERTScore (Ф2.3). None в старых профилях — обратная совместимость;
    # при наличии должен совпадать с энкодером, которым считаются sem-метрики
    # на инференсе (проверка соответствия — fail-fast на стороне KGS).
    encoder: Optional[str] = None

    # Классификация
    classification_mode: ClassificationMode = "kernel"
    classification_alpha: float = 10.0
    q_thr_lex: Optional[float] = None
    q_thr_sem: Optional[float] = None
    q_thr_comp: Optional[float] = None

    # Эффективные z-пороги ν (производные от q_thr_*)
    nu_lex_lo: Optional[float] = None
    nu_lex_hi: Optional[float] = None
    nu_sem_lo: Optional[float] = None
    nu_sem_hi: Optional[float] = None
    nu_comp_lo: Optional[float] = None
    nu_comp_hi: Optional[float] = None

    model_config = {"extra": "allow"}  # терпим лишние поля старых профилей

    @model_validator(mode="after")
    def _kernel_requires_thresholds(self) -> "CalibrationProfile":
        if self.classification_mode == "kernel" and any(
            v is None for v in (self.q_thr_lex, self.q_thr_sem, self.q_thr_comp)
        ):
            raise ValueError(
                "classification_mode='kernel' требует q_thr_lex/q_thr_sem/q_thr_comp."
            )
        return self
