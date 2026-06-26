"""Контракт API KGS (итеративное реферирование + диагностика).

Зеркалит KGS/api/server.py (запросы) и форму ответов summarizer/iterative
(KGS/src/iterative_summarizer.trajectory_to_dict). Вынесено в shared для
типизации kgs_client и генерации OpenAPI без torch/transformers.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Ключевые слова на входе KGS ──────────────────────────────────────────────
class KeywordItem(BaseModel):
    word: str
    weight: Optional[float] = None


# ── /summarize (однопроходный, E2/E3) ────────────────────────────────────────
class SummarizeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}  # поле model_overrides — часть реального API

    text: str
    keywords: list[KeywordItem] = Field(default_factory=list)
    use_keywords: bool = True
    generation_overrides: dict[str, Any] = Field(default_factory=dict)
    model_overrides: dict[str, Any] = Field(default_factory=dict)
    system_prompt_base: Optional[str] = None
    system_prompt_keywords_addendum: Optional[str] = None


class SummarizeResponse(BaseModel):
    summary: str
    keywords_used: str = ""
    prompt_tokens: Optional[int] = None
    generated_length: Optional[int] = None
    model: str
    time_ms: Optional[int] = None


# ── /iterate (Алгоритм 2.1, E4/E5) ───────────────────────────────────────────
class IterateRequest(BaseModel):
    text: str
    keywords: list[KeywordItem] = Field(default_factory=list)
    calibration_name: str = Field(..., description="Имя файла профиля в KGS/calibration.")
    t_max: int = 5
    stagnation_window: int = 3
    stagnation_eps: float = 0.01
    theta_0: Optional[dict[str, Any]] = Field(
        None, description="Начальные {instruction, format, k, temperature, target_words}.",
    )


class TrajectoryStep(BaseModel):
    """Один шаг траектории итеративного реферирования."""

    iteration: int
    theta: dict[str, Any]
    summary_text: str
    summary_chars: int
    summary_length_words: int
    lex_score: float
    sem_score: float
    comp_ratio: float
    z_lex: float
    z_sem: float
    z_comp: float
    diagnostic_class: int = Field(..., ge=1, le=7, description="Класс c1..c7.")
    class_name: str
    class_code: str
    q_inf: float = Field(..., description="Q_inf == Q (референс-независимая).")
    action_applied: str = ""
    prompt_tokens: Optional[int] = None
    generation_time_s: Optional[float] = None
    timing: dict[str, Any] = Field(default_factory=dict)


class IterateResponse(BaseModel):
    best_summary: str
    best_q_inf: float
    best_iteration: int
    total_iterations: int
    reached_target: bool
    stop_reason: str
    final_diagnostic_class: int = Field(..., ge=1, le=7)
    final_class_code: str
    final_z: dict[str, float]
    best_z: dict[str, float]
    total_time_s: Optional[float] = None
    timing: dict[str, Any] = Field(default_factory=dict)
    trajectory: list[TrajectoryStep]
    model: str
    calibration: str
    time_ms: Optional[int] = None


# ── Служебные ────────────────────────────────────────────────────────────────
class LoadModelRequest(BaseModel):
    # Имена полей повторяют реальный API KGS (model_name/model_loaded) — отключаем
    # защиту pydantic-namespace "model_", чтобы не было ложных предупреждений.
    model_config = {"protected_namespaces": ()}

    model_name: str


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model: Optional[str] = None
    model_loaded: bool = False


class ModelsResponse(BaseModel):
    current: Optional[str] = None
    available: list[str] = Field(default_factory=list)
    cached: list[str] = Field(default_factory=list)  # модели в HF-кэше (быстрая загрузка)
    loaded: bool = False


class PromptsRequest(BaseModel):
    instructions: dict[str, str] = Field(default_factory=dict)
    target_words: dict[str, int] = Field(default_factory=dict)
