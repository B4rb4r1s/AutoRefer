"""schemas.py — pydantic-модели контракта TSM ↔ KGS (бриф §5).

Минимум полей, синхронные запросы/ответы. Это финальный контракт Ф0:
KGS (второй бриф) опирается именно на него.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Семь диагностических классов (бриф §1, §2).
DiagClass = Literal["c1", "c2", "c3", "c4", "c5", "c6", "c7"]


class ZScores(BaseModel):
    """z-отклонения относительно калибровочного профиля."""
    lex: float
    sem: float
    comp: float


class RawMetrics(BaseModel):
    """Сырые базовые метрики (для прозрачности)."""
    lex: float
    sem: float
    comp: float


# ── /diagnose ───────────────────────────────────────────────────────────
class DiagnoseRequest(BaseModel):
    """Основной путь: TSM сам считает базовые метрики, нормализует, классифицирует.

    publication_id + abstract_id — необязательны. Если переданы ОБА — метрики
    пишутся в similarity_metrics (FK). Иначе диагноз считается в памяти и не
    записывается (см. бриф §6 и решение Ф0).
    """
    original_text: str = Field(min_length=1)
    summary_text: str = Field(min_length=1)
    profile_id: str
    publication_id: Optional[int] = None
    abstract_id: Optional[int] = None


class DiagnoseResponse(BaseModel):
    """Выход диагностики. Поле `class` сериализуется через алиас."""
    model_config = ConfigDict(populate_by_name=True)

    z: ZScores
    diag_class: DiagClass = Field(alias="class")
    q: float
    metrics: Optional[RawMetrics] = None


# ── /diagnose/from-metrics ──────────────────────────────────────────────
class DiagnoseFromMetricsRequest(BaseModel):
    """Для дашборда и батч-раннера: метрики уже посчитаны, пересчёта нет."""
    s_lex: float
    s_sem: float
    s_comp: float
    profile_id: str


# ── /calibrate ──────────────────────────────────────────────────────────
class CalibrateRequest(BaseModel):
    """Запуск калибровки на парах ОТ–АР, выбранных из БД (бриф §4).

    Фильтр корпуса — `source` (в БД «480» лежит в колонке publications.source) +
    опциональный `tag`. k-fold и бутстрэп — опциональны: `kfold` < 2 → обычные
    mean/std; `bootstrap` == 0 → без доверительных интервалов.
    """
    source: str = "480"
    tag: Optional[str] = None
    h_lex: float = 1.0     # лексическая ось симметрична; настраиваемо на всякий случай
    h_sem: float = 2.0
    h_comp: float = 1.5
    beta: float = 2.0
    alpha: float = 20.0
    kfold: int = 5         # < 2 → обычная оценка mean/std (без фолдов)
    bootstrap: int = 0     # 0 → без бутстрэп-CI; >0 — число ресэмплов
    encoder: Optional[str] = None
    label: Optional[str] = None


class CalibrateResponse(BaseModel):
    profile_id: str
    corpus_size: int
    outliers_removed: int
    method: str  # "kfold_avg" | "plain"
    normality_p: dict[str, float]


# ── /profiles ───────────────────────────────────────────────────────────
class ProfileSummary(BaseModel):
    profile_id: str
    label: Optional[str] = None
    created_at: Optional[str] = None
    encoder: Optional[str] = None
    corpus_size: Optional[int] = None


# ── /health ─────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    profiles_count: int
    db: str  # "configured" | "unset"
