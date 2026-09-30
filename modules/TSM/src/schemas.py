"""schemas.py — pydantic-модели контракта TSM ↔ KGS (бриф §5).

Минимум полей, синхронные запросы/ответы. Это финальный контракт Ф0:
KGS (второй бриф) опирается именно на него.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Семь диагностических классов (бриф §1, §2).
DiagClass = Literal["c1", "c2", "c3", "c4", "c5", "c6", "c7"]


class ErrorResponse(BaseModel):
    """Тело любой ошибки сервиса: FastAPI отдаёт единственное поле `detail`."""
    detail: str = Field(
        description="Человекочитаемая причина отказа (русский язык)",
        examples=["Профиль 'calib-480-v15-rRl' не найден"])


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
    # Целевая длина реферата (в СЛОВАХ), заданная оператором при генерации.
    # Если указана — ось сжатия нормируется относительно ЦЕЛИ, а не корпуса:
    #   μ_comp = target_words / слов(оригинал),  σ_comp — из калибровки.
    # Тогда реферат короче цели → z_comp<0 → «избыточное сжатие» (см. service).
    target_words: Optional[int] = Field(default=None, gt=0)


class QComponents(BaseModel):
    """Покомпонентные вклады в Q (бриф §2): Q = ¼·(q_lex+q_sem+q_comp+q_align)."""
    q_lex: float
    q_sem: float
    q_comp: float
    q_align: float


class DiagnoseResponse(BaseModel):
    """Выход диагностики. Поле `class` сериализуется через алиас."""
    model_config = ConfigDict(populate_by_name=True)

    z: ZScores
    diag_class: DiagClass = Field(alias="class")
    q: float
    metrics: Optional[RawMetrics] = None
    components: Optional[QComponents] = None


# ── /diagnose/from-metrics ──────────────────────────────────────────────
class DiagnoseFromMetricsRequest(BaseModel):
    """Для дашборда и батч-раннера: метрики уже посчитаны, пересчёта нет."""
    s_lex: float
    s_sem: float
    s_comp: float
    profile_id: str
    # Опциональная подмена среднего оси сжатия (целевая длина/длина оригинала).
    # Если задано — z_comp = (s_comp − target_comp_mean) / σ_comp (σ из профиля).
    target_comp_mean: Optional[float] = Field(default=None, gt=0)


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


# ── /validation/analyze (экспертная валидация, § 4.3.4) ─────────────────
class ValidationItem(BaseModel):
    """Позиция экспертной выборки: реферат и его роль в дизайне."""
    item_id: int
    abstract_id: int
    role: str = "core"                    # core | strata | anchor_*
    diag_class: Optional[str] = Field(default=None, alias="class")

    model_config = ConfigDict(populate_by_name=True)


class ValidationRating(BaseModel):
    """Оценка позиции одним экспертом (шкалы 1–5 + отмеченные недостатки)."""
    item_id: int
    expert: str
    coherence: Optional[int] = None
    consistency: Optional[int] = None
    fluency: Optional[int] = None
    relevance: Optional[int] = None
    defects: list[str] = Field(default_factory=list)


class ValidationRequest(BaseModel):
    """Вход анализа: выборка, оценки и соответствие «недостаток → класс».

    Автоматические оценки TSM берёт сам: сохранённые метрики из БД + профиль.
    Portal их не считает и не присылает.
    """
    profile_id: str
    items: list[ValidationItem]
    ratings: list[ValidationRating]
    experts: list[str] = Field(default_factory=list)
    defect_map: dict[str, str] = Field(
        default_factory=dict,
        description="код недостатка → диагностический класс, напр. {\"copying\": \"c2\"}")
    scope: str = Field(default="core", description="core — случайное ядро | all — вся выборка")
    method: str = Field(default="spearman", description="spearman | kendall")
    vote: str = Field(default="majority", description="majority | any")
    bootstrap: int = Field(default=2000, ge=0)
    seed: int = 0


# ── /validation/analyze-ranking (ранжирование, § 4.3.4) ─────────────────
class RankingCandidate(BaseModel):
    """Реферат-кандидат набора: связь cand_id ↔ реферат (для подъёма метрик)."""
    cand_id: int
    abstract_id: int


class RankingDocRanking(BaseModel):
    """Упорядочение набора одним экспертом: {cand_id: ранг}, 1 — лучший."""
    expert: str
    ranks: dict[str, int] = Field(default_factory=dict)


class RankingDocument(BaseModel):
    """Документ с набором рефератов и упорядочениями экспертов."""
    item_id: int
    candidates: list[RankingCandidate]
    rankings: list[RankingDocRanking] = Field(default_factory=list)


class RankingAnalyzeRequest(BaseModel):
    """Вход анализа ранжирования: документы, наборы и ранги (метрики — из БД)."""
    profile_id: str
    documents: list[RankingDocument]
    method: str = Field(default="spearman", description="spearman | kendall")
    bootstrap: int = Field(default=2000, ge=0)
    seed: int = 0
