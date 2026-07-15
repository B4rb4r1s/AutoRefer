"""schemas.py — pydantic-контракт API портала (бриф §3–§6).

Принципы:
- Три бинарных параметра режима (§4) носят имена KGS — ``use_keywords`` /
  ``use_feedback`` / ``revise`` — чтобы провенанс §9 совпадал с ``resolved``
  в ответах KGS. ``use_feedback=False`` — однопроходная генерация.
- Пресеты E1–E5 — дело UI (кнопка выставляет три флага); в конфиге поле
  ``preset`` — только метка для провенанса, флаги оно НЕ меняет.
- θ0 зеркалит KGS Theta опциональными полями: не-None поля уходят в KGS как
  есть, остальное решает KGS. Параметры калибровки — свободный объект,
  владелец контракта — TSM.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

RunKind = Literal["single", "experiment", "experiment_item", "calibration", "study"]
RunStatusName = Literal["pending", "running", "done", "error", "cancelled", "interrupted"]


# ────────────────────────────────────────────────────────────────────────
# Конфигурация прогона (операторские настройки §4)
# ────────────────────────────────────────────────────────────────────────

class Theta0(BaseModel):
    """Начальные параметры модели θ0 (зеркало KGS Theta; всё опционально).

    Не-None поля передаются в KGS как есть; незаданные KGS заполняет своими
    дефолтами. ``instruction``/``fmt`` — id из реестров KGS (``/registries``);
    ``instruction_text``/``format_template`` — собственные override-тексты.
    """
    instruction: Optional[str] = Field(default=None, description="ι — id инструкции из реестра KGS")
    fmt: Optional[str] = Field(default=None, description="f — id формата подачи терминов")
    k: Optional[int] = Field(default=None, ge=1, description="число терминов в промпте")
    temperature: Optional[float] = Field(default=None, gt=0, description="τ — температура генерации")
    target_words: Optional[int] = Field(default=None, ge=1, description="s — целевая длина, слов")
    instruction_text: Optional[str] = Field(default=None, description="свой текст инструкции (override ι)")
    format_template: Optional[str] = Field(default=None, description="свой шаблон формата c {keywords} (override f)")

    def to_payload(self) -> Optional[Dict[str, Any]]:
        """Словарь не-None полей для KGS; None, если не задано ничего."""
        data = {k: v for k, v in self.model_dump().items() if v is not None}
        return data or None


class TermsSource(BaseModel):
    """Источник ключевых терминов (§4): метод KWE и параметры извлечения."""
    method: str = Field(default="dep_tree", description="метод KWE (GET /api/kwe/methods)")
    top_k: int = Field(default=15, ge=1, description="сколько терминов извлекать")
    params: Dict[str, Any] = Field(default_factory=dict, description="параметры извлечения per-request (контракт KWE)")


class RunConfig(BaseModel):
    """Полная конфигурация прогона (§4) — она же провенанс эксперимента (§9)."""

    # Режим генерации — три независимых бинарных параметра (имена как у KGS).
    use_keywords: bool = Field(default=True, description="с ключевыми терминами / без")
    use_feedback: bool = Field(default=True, description="итерационная генерация / однопроходная")
    revise: bool = Field(default=False, description="ревизия: передавать предыдущий реферат")
    preset: Optional[Literal["E1", "E2", "E3", "E4", "E5"]] = Field(
        default=None,
        description="метка пресета для провенанса; флаги НЕ меняет (их выставляет UI)",
    )

    # Генерация (KGS).
    model: Optional[str] = Field(default=None, description="модель генерации (GET /api/kgs/models)")
    backend: Optional[str] = Field(
        default=None,
        description="бэкенд KGS: transformers | ollama | openrouter (облако) | dummy")
    theta0: Optional[Theta0] = None
    t_max: Optional[int] = Field(default=None, ge=1, description="бюджет итераций T_max (итерационный режим)")

    # Источник терминов (KWE) — используется при use_keywords=True.
    terms: TermsSource = Field(default_factory=TermsSource)

    # Диагностика (TSM, через KGS).
    profile_id: str = Field(description="калибровочный профиль TSM")

    # Предобработка нового текста (data/preprocessing.py TextCleaner).
    clean: bool = Field(default=False, description="применить очистку к переданному тексту")


class RunRequest(BaseModel):
    """Одиночный прогон: либо новый текст (+title), либо публикация из БД."""
    text: Optional[str] = Field(default=None, description="текст документа (новая публикация)")
    title: Optional[str] = Field(default=None, description="заголовок новой публикации")
    publication_id: Optional[int] = Field(default=None, description="существующая публикация из БД")
    config: RunConfig

    @model_validator(mode="after")
    def _one_source(self) -> "RunRequest":
        has_text = bool(self.text and self.text.strip())
        if has_text == (self.publication_id is not None):
            raise ValueError("нужно ровно одно из: непустой text ИЛИ publication_id")
        return self


# ────────────────────────────────────────────────────────────────────────
# Эксперименты (§5) и калибровка (§6)
# ────────────────────────────────────────────────────────────────────────

class CorpusSelection(BaseModel):
    """Подвыборка корпуса (§8): фильтры по publications либо явные id."""
    source: Optional[str] = Field(default="480", description="publications.source (целевой корпус — 480)")
    tag: Optional[str] = Field(default=None, description="publications.tag (научная область)")
    limit: Optional[int] = Field(default=None, ge=1, description="ограничение размера выборки")
    ids: Optional[List[int]] = Field(default=None, description="явный список id (перекрывает фильтры)")


class ExperimentRequest(BaseModel):
    """Эксперимент = конфигурация §4, применённая к подвыборке корпуса."""
    config: RunConfig
    selection: CorpusSelection = Field(default_factory=CorpusSelection)


class FactorialDesign(BaseModel):
    """Факторный дизайн (§9): оси перебора — списки уровней.

    Ось с непустым списком варьируется; пустая/None — берётся из ``base``.
    Итоговая сетка — декартово произведение всех варьируемых осей. Имена осей
    совпадают с полями RunConfig (флаги режима, модель/бэкенд, θ0, T_max,
    источник терминов, профиль).
    """
    use_keywords: Optional[List[bool]] = None
    use_feedback: Optional[List[bool]] = None
    revise: Optional[List[bool]] = None
    model: Optional[List[str]] = None
    backend: Optional[List[Optional[str]]] = None
    # Ось ПАР «бэкенд · модель»: уровни вида "ollama|qwen2.5:7b-instruct",
    # "openrouter|deepseek/deepseek-chat-v3-0324:free". Задаёт backend и model
    # разом — независимые оси model × backend дали бы невалидные комбинации
    # (модель принадлежит своему бэкенду). Основной способ сравнить локальные
    # и облачные технологии, в т.ч. одну модель через разные бэкенды.
    model_backend: Optional[List[str]] = None
    profile_id: Optional[List[str]] = None
    terms_method: Optional[List[str]] = None
    t_max: Optional[List[int]] = None
    instruction: Optional[List[str]] = None
    fmt: Optional[List[str]] = None
    k: Optional[List[int]] = None
    temperature: Optional[List[float]] = None
    target_words: Optional[List[int]] = None

    def factors(self) -> Dict[str, list]:
        """Только варьируемые оси (непустые списки уровней)."""
        return {k: v for k, v in self.model_dump().items() if v}


class StudyRequest(BaseModel):
    """Запуск факторного перебора над подвыборкой корпуса (§9)."""
    base: RunConfig = Field(description="фиксированная конфигурация; оси дизайна её перекрывают")
    design: FactorialDesign = Field(default_factory=FactorialDesign)
    selection: CorpusSelection = Field(default_factory=CorpusSelection)


class CalibrationRequest(BaseModel):
    """Параметры калибровки — передаются в TSM /calibrate КАК ЕСТЬ.

    Владелец контракта — TSM (см. его swagger: source, tag, h_sem, h_comp,
    beta, alpha, kfold, bootstrap, encoder, label). Portal не дублирует поля.
    """
    model_config = ConfigDict(extra="allow")


# ────────────────────────────────────────────────────────────────────────
# Ответы
# ────────────────────────────────────────────────────────────────────────

class RunAccepted(BaseModel):
    """Задача принята в фон (202)."""
    run_id: int
    status: RunStatusName = "pending"


class RunInfo(BaseModel):
    """Строка portal_runs: состояние/конфигурация/результат прогона."""
    run_id: int
    kind: RunKind
    status: RunStatusName
    parent_id: Optional[int] = None
    publication_id: Optional[int] = None
    config: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None
    progress: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class RunList(BaseModel):
    total: int
    items: List[RunInfo]


class ExperimentDetail(BaseModel):
    """Эксперимент (родительский прогон) + его элементы по документам."""
    experiment: "RunInfo"
    items: List["RunInfo"]


class StudyDetail(BaseModel):
    """Исследование (факторный перебор) + его конфигурации-эксперименты."""
    study: "RunInfo"
    experiments: List["RunInfo"]


class PublicationInfo(BaseModel):
    """Лёгкая строка публикации для выбора подвыборки (без текстов)."""
    id: int
    title: str
    tag: Optional[str] = None
    source: Optional[str] = None
    chars: Optional[int] = None
    has_clean: bool = False
    has_author_abstract: bool = False


class PublicationList(BaseModel):
    total: int
    items: List[PublicationInfo]


class LoadModelRequest(BaseModel):
    """Прокси выбора модели: portal модели не грузит, зовёт KGS /load_model."""
    model: str
    backend: Optional[str] = Field(
        default=None, description="transformers | ollama | openrouter | dummy")


class ServiceStatus(BaseModel):
    """Индикатор доступности одного сервиса (§7)."""
    status: Literal["ok", "unavailable", "error", "dummy", "not_configured"]
    url: Optional[str] = None
    latency_ms: Optional[float] = None
    detail: Optional[str] = None


class ServicesResponse(BaseModel):
    """Индикаторы всех зависимостей портала."""
    kwe: ServiceStatus
    kgs: ServiceStatus
    tsm: ServiceStatus
    db: ServiceStatus


class HealthResponse(BaseModel):
    """Собственный health портала (быстрый, без опроса соседей)."""
    status: str
    version: str
    db: Literal["configured", "not_configured"]
