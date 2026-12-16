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
    lex: float = Field(description="Лексическая ось: > 0 — избыточное копирование "
                                   "оригинала, < 0 — утрата терминологии")
    sem: float = Field(description="Семантическая ось: < 0 — смысл передан не "
                                   "полностью, > 0 — семантический выброс")
    comp: float = Field(description="Ось сжатия: > 0 — реферат длиннее нормы "
                                    "(или цели), < 0 — короче")


class RawMetrics(BaseModel):
    """Сырые базовые метрики (для прозрачности)."""
    lex: float = Field(description="ROUGE-L (precision) реферата относительно оригинала")
    sem: float = Field(description="BERTScore F1 реферата относительно оригинала "
                                   "(энкодер — из профиля)")
    comp: float = Field(description="Коэффициент сжатия: длина реферата / длина "
                                    "оригинала (единица — из профиля, по умолчанию символы)")


# ── /diagnose ───────────────────────────────────────────────────────────
class DiagnoseRequest(BaseModel):
    """Основной путь: TSM сам считает базовые метрики, нормализует, классифицирует.

    publication_id + abstract_id — необязательны. Если переданы ОБА — метрики
    пишутся в similarity_metrics (FK). Иначе диагноз считается в памяти и не
    записывается (см. бриф §6 и решение Ф0).
    """
    expected_encoder: Optional[str] = None
    expected_revision: Optional[str] = None
    original_text: str = Field(min_length=1, description="Текст оригинала")
    summary_text: str = Field(min_length=1, description="Текст реферата")
    profile_id: str = Field(description="Калибровочный профиль (`GET /profiles`)")
    publication_id: Optional[int] = Field(
        default=None,
        description="Публикация в БД. Вместе с `abstract_id` включает запись "
                    "метрик в `similarity_metrics`")
    abstract_id: Optional[int] = Field(
        default=None,
        description="Реферат в БД. Вместе с `publication_id` включает запись метрик")
    # Если указана — ось сжатия нормируется относительно ЦЕЛИ, а не корпуса:
    #   μ_comp = target_words / слов(оригинал),  σ_comp — из калибровки.
    target_words: Optional[int] = Field(
        default=None, gt=0,
        description="Целевая длина реферата в словах. Если задана, сжатие "
                    "оценивается относительно цели, а не нормы корпуса")


class QComponents(BaseModel):
    """Покомпонентные вклады в Q (бриф §2): Q = ¼·(q_lex+q_sem+q_comp+q_align)."""
    q_lex: float = Field(description="Лексическая компонента, (0, 1]")
    q_sem: float = Field(description="Семантическая компонента, (0, 1]")
    q_comp: float = Field(description="Компонента сжатия, (0, 1]")
    q_align: float = Field(description="Согласованность лексической и "
                                       "семантической осей, (0, 1]")


class DiagnoseResponse(BaseModel):
    """Выход диагностики. Поле `class` сериализуется через алиас."""
    model_config = ConfigDict(populate_by_name=True)

    profile_id: Optional[str] = None
    encoder: Optional[str] = None
    profile_revision: Optional[str] = None
    z: ZScores = Field(description="Отклонения по трём осям в единицах σ "
                                   "калибровочного корпуса")
    diag_class: DiagClass = Field(
        alias="class",
        description="Диагноз: c1 — целевая зона; c2 — избыточное копирование; "
                    "c3 — семантическая неполнота; c4 — лексическая неполнота; "
                    "c5 — недостаточное сжатие; c6 — избыточное сжатие; "
                    "c7 — семантический выброс")
    q: float = Field(description="Метрика качества Q ∈ (0, 1]; сравнима только "
                                 "внутри одного профиля")
    metrics: Optional[RawMetrics] = Field(default=None,
                                          description="Сырые базовые метрики")
    components: Optional[QComponents] = Field(
        default=None, description="Вклады четырёх компонент в Q (с равными весами)")


# ── /diagnose/from-metrics ──────────────────────────────────────────────
class DiagnoseFromMetricsRequest(BaseModel):
    """Для дашборда и батч-раннера: метрики уже посчитаны, пересчёта нет."""
    s_lex: float = Field(allow_inf_nan=False, description="ROUGE-L (precision) реферата относительно оригинала")
    s_sem: float = Field(allow_inf_nan=False, description="BERTScore F1, посчитанный тем же энкодером, "
                                     "что и в профиле")
    s_comp: float = Field(allow_inf_nan=False, description="Коэффициент сжатия в единицах профиля")
    profile_id: str = Field(description="Калибровочный профиль (`GET /profiles`)")
    # z_comp = (s_comp − target_comp_mean) / σ_comp (σ из профиля).
    target_comp_mean: Optional[float] = Field(
        default=None, gt=0, allow_inf_nan=False,
        description="Целевой коэффициент сжатия (целевая длина / длина "
                    "оригинала). Если задан, заменяет среднее оси сжатия из профиля")


# ── /calibrate ──────────────────────────────────────────────────────────
class CalibrateRequest(BaseModel):
    """Запуск калибровки на парах ОТ–АР, выбранных из БД (бриф §4).

    Фильтр корпуса — `source` (в БД «480» лежит в колонке publications.source) +
    опциональный `tag`. k-fold и бутстрэп — опциональны: `kfold` < 2 → обычные
    mean/std; `bootstrap` == 0 → без доверительных интервалов.
    """
    test_ids: list[int] | None = Field(default=None, min_length=1)
    test_size: int | None = Field(default=None, ge=1)
    split_seed: int = Field(default=0, ge=0)
    fold_seed: int = Field(default=0, ge=0)
    update_profile: Optional[str] = None
    source: str = Field(default="480",
                        description="Набор публикаций (`publications.source`) с "
                                    "авторскими рефератами")
    tag: Optional[str] = Field(default=None,
                               description="Ограничить выборку тегом (научной областью)")
    h_lex: float = Field(default=1.0,
                         description="Асимметрия ядра штрафа по лексической оси "
                                     "(1 — симметрично)")
    h_sem: float = Field(default=2.0,
                         description="Асимметрия по семантической оси: > 1 — мягче "
                                     "штраф за положительные отклонения")
    h_comp: float = Field(default=1.5, description="Асимметрия по оси сжатия")
    beta: float = Field(default=2.0,
                        description="Крутизна перехода между ветвями асимметричного ядра")
    alpha: float = Field(default=20.0,
                         description="Перцентиль (%) для порогов классов: чем "
                                     "больше, тем строже целевая зона")
    kfold: int = Field(default=5,
                       description="Число фолдов для оценки μ/σ; < 2 — обычные "
                                   "среднее и стандартное отклонение")
    bootstrap: int = Field(default=0,
                           description="Число бутстрэп-повторов для доверительных "
                                       "интервалов; 0 — не считать")
    encoder: Optional[str] = Field(
        default=None,
        description="Энкодер BERTScore. Без явного выбора сохраняется энкодер "
                    "обновляемого профиля, для нового используется энкодер сервиса")
    label: Optional[str] = Field(default=None, description="Подпись профиля для списков выбора")


class CalibrateResponse(BaseModel):
    """Итог калибровки: созданный профиль и характеристики выборки."""
    split: dict | None = None
    profile_sha256: str | None = None
    profile_id: str = Field(description="Идентификатор созданного профиля")
    corpus_size: int = Field(description="Число пар «оригинал — авторский реферат» в выборке")
    outliers_removed: int = Field(description="Сколько пар отсеяно как выбросы (3σ)")
    method: str = Field(description="Оценка нормировки: `kfold_avg` (по фолдам) "
                                    "или `plain`")
    normality_p: dict[str, float] = Field(
        description="p-значения проверки нормальности распределений по осям")


# ── /profiles ───────────────────────────────────────────────────────────
class ProfileSummary(BaseModel):
    """Краткие сведения о профиле для списков выбора."""
    test_ids: list[int] | None = None
    profile_revision: str | None = None
    encoder_local: bool = False
    is_default: bool = False
    configured_encoder: Optional[str] = None
    profile_id: str = Field(description="Идентификатор профиля")
    label: Optional[str] = Field(default=None, description="Подпись профиля")
    created_at: Optional[str] = Field(default=None, description="Время создания")
    encoder: Optional[str] = Field(default=None, description="Энкодер BERTScore профиля")
    corpus_size: Optional[int] = Field(default=None,
                                       description="Размер калибровочной выборки")


# ── /health ─────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    """Состояние сервиса."""
    status: str = Field(description="`ok`, если процесс жив")
    profiles_count: int = Field(description="Число доступных калибровочных профилей")
    db: str = Field(description="`configured` — задан `DB_DSN`, метрики "
                                "записываются; `unset` — не записываются")


# ── /validation/analyze (экспертная валидация, § 4.3.4) ─────────────────
class ValidationItem(BaseModel):
    """Позиция экспертной выборки: реферат и его роль в дизайне."""
    item_id: int = Field(description="Номер позиции экспертного исследования")
    abstract_id: int = Field(description="Реферат позиции; его метрики TSM берёт из БД")
    role: str = Field(default="core",
                      description="Роль в выборке: `core` (случайное ядро), "
                                  "`strata` (добор классов), `anchor_*` (якоря)")
    diag_class: Optional[str] = Field(default=None, alias="class",
                                      description="Диагноз реферата c1…c7")

    model_config = ConfigDict(populate_by_name=True)


class ValidationRating(BaseModel):
    """Оценка позиции одним экспертом (шкалы 1–5 + отмеченные недостатки)."""
    item_id: int = Field(description="Номер позиции")
    expert: str = Field(description="Код эксперта")
    coherence: Optional[int] = Field(default=None, description="Связность, 1–5")
    consistency: Optional[int] = Field(
        default=None, description="Фактологическая согласованность с документом, 1–5")
    fluency: Optional[int] = Field(default=None,
                                   description="Беглость (языковая правильность), 1–5")
    relevance: Optional[int] = Field(default=None,
                                     description="Релевантность содержания, 1–5")
    defects: list[str] = Field(default_factory=list,
                               description="Коды отмеченных недостатков")


class ValidationRequest(BaseModel):
    """Вход анализа: выборка, оценки и соответствие «недостаток → класс».

    Автоматические оценки TSM берёт сам: сохранённые метрики из БД + профиль.
    Portal их не считает и не присылает.
    """
    profile_id: str = Field(description="Профиль, относительно которого считаются Q и z")
    items: list[ValidationItem] = Field(description="Позиции выборки")
    ratings: list[ValidationRating] = Field(description="Оценки экспертов")
    experts: list[str] = Field(default_factory=list,
                               description="Коды экспертов. Пусто — все из `ratings`")
    defect_map: dict[str, str] = Field(
        default_factory=dict,
        description="код недостатка → диагностический класс, напр. {\"copying\": \"c2\"}")
    scope: str = Field(default="core", description="core — случайное ядро | all — вся выборка")
    method: str = Field(default="spearman", description="spearman | kendall")
    vote: str = Field(default="majority", description="majority | any")
    bootstrap: int = Field(default=2000, ge=0,
                           description="Число бутстрэп-повторов для доверительных интервалов")
    seed: int = Field(default=0, description="Зерно генератора для воспроизводимости бутстрэпа")


# ── /validation/analyze-ranking (ранжирование, § 4.3.4) ─────────────────
class RankingCandidate(BaseModel):
    """Реферат-кандидат набора: связь cand_id ↔ реферат (для подъёма метрик)."""
    cand_id: int = Field(description="Номер кандидата в наборе документа")
    abstract_id: int = Field(description="Реферат кандидата; метрики берутся из БД")


class RankingDocRanking(BaseModel):
    """Упорядочение набора одним экспертом: {cand_id: ранг}, 1 — лучший."""
    expert: str = Field(description="Код эксперта")
    ranks: dict[str, int] = Field(
        default_factory=dict,
        description="Ранги кандидатов: `{cand_id: ранг}`, 1 — лучший; равные "
                    "ранги — ничья")


class RankingDocument(BaseModel):
    """Документ с набором рефератов и упорядочениями экспертов."""
    item_id: int = Field(description="Номер документа в экспертном исследовании")
    candidates: list[RankingCandidate] = Field(description="Рефераты-кандидаты")
    rankings: list[RankingDocRanking] = Field(default_factory=list,
                                              description="Упорядочения экспертов")


class RankingAnalyzeRequest(BaseModel):
    """Вход анализа ранжирования: документы, наборы и ранги (метрики — из БД)."""
    profile_id: str = Field(description="Профиль, относительно которого считается Q")
    documents: list[RankingDocument] = Field(description="Документы с наборами и рангами")
    method: str = Field(default="spearman", description="spearman | kendall")
    bootstrap: int = Field(default=2000, ge=0,
                           description="Число бутстрэп-повторов (ДИ попарной точности)")
    seed: int = Field(default=0, description="Зерно генератора для воспроизводимости бутстрэпа")
