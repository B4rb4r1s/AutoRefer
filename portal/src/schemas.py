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

RunKind = Literal["single", "experiment", "experiment_item", "calibration",
                  "study", "ingest", "ingest_item"]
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

    # Язык реферирования: ru (диагноз TSM, итерации) | en (однопроходно, без
    # диагноза и без ключевых слов — KWE только русский). По умолчанию ru.
    lang: Literal["ru", "en"] = Field(default="ru", description="язык реферата: ru | en")

    # Генерация (KGS).
    model: Optional[str] = Field(default=None, description="модель генерации (GET /api/kgs/models)")
    backend: Optional[str] = Field(
        default=None,
        description="бэкенд KGS: transformers | ollama | openrouter (облако) | dummy")
    theta0: Optional[Theta0] = None
    t_max: Optional[int] = Field(default=None, ge=1, description="бюджет итераций T_max (итерационный режим)")
    # Размышление (reasoning) модели: None → дефолт KGS; False — отключить
    # (обычно для реферирования); True — включить. Параметр генерации, ось §9.
    think: Optional[bool] = Field(
        default=None,
        description="размышление reasoning-модели: null — по умолчанию KGS, false/true — задать")
    # Контекстное окно Ollama (num_ctx): null — максимум модели (по умолчанию);
    # иначе явное значение в токенах (4096/8192/…). Важно для длинных статей:
    # маленькое окно молча обрезает вход. Параметр генерации, ось §9.
    num_ctx: Optional[int] = Field(
        default=None, ge=512,
        description="контекстное окно: null — максимум модели, иначе токены")

    # Источник терминов (KWE) — используется при use_keywords=True.
    terms: TermsSource = Field(default_factory=TermsSource)

    # Диагностика (TSM, через KGS). Нужен для lang=ru; для lang=en диагноза нет.
    profile_id: Optional[str] = Field(default=None, description="калибровочный профиль TSM (обязателен для lang=ru)")

    # Предобработка нового текста (data/preprocessing.py TextCleaner).
    clean: bool = Field(default=False, description="применить очистку к переданному тексту")

    @model_validator(mode="after")
    def _profile_for_ru(self) -> "RunConfig":
        if self.lang == "ru" and not self.profile_id:
            raise ValueError("profile_id обязателен для lang=ru (диагностика TSM)")
        return self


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
    think: Optional[List[Optional[bool]]] = None
    # Уровни контекстного окна: null — максимум модели, иначе токены (4096/…).
    num_ctx: Optional[List[Optional[int]]] = None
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
# Экспертная валидация метрики (§ 4.3.4)
# ────────────────────────────────────────────────────────────────────────

class SampleDesign(BaseModel):
    """Параметры отбора выборки — настраиваются при подготовке опроса.

    ``core`` / ``strata`` / ``anchors`` — размеры частей (случайное ядро, добор
    редких классов, якоря). Если задан ``total``, эти три числа трактуются как
    пропорции и масштабируются до суммы ``total`` (70/20/10 при total=80 →
    56/16/8). Чисто стратифицированный режим — ``core=0``.
    """
    core: int = Field(default=70, ge=0, description="случайное ядро (на нём считаются корреляции)")
    strata: int = Field(default=20, ge=0, description="добор редких диагностических классов")
    anchors: int = Field(default=10, ge=0, description="якоря: авторские + предельные машинные")
    total: Optional[int] = Field(default=None, ge=0,
                                 description="общий объём; включает пропорциональное масштабирование")
    min_per_class: int = Field(default=10, ge=1, description="целевая наполненность каждого класса")
    source: Optional[str] = Field(default="480", description="фильтр корпуса (publications.source)")
    study_id: Optional[int] = Field(
        default=None,
        description="ограничить выборку выходами факторного исследования (§9); "
                    "при заданном — source не применяется")
    full: bool = Field(
        default=False,
        description="взять весь пул целиком, без сэмплирования и якорей "
                    "(для анкеты по всему исследованию)")
    seed: int = Field(default=0, description="зерно отбора и порядка предъявления (воспроизводимость)")


class RankingDesign(BaseModel):
    """Параметры отбора для ранжирования (kind='ranking').

    Единица — документ с несколькими рефератами РАЗНЫХ моделей; эксперт
    упорядочивает их от лучшего к худшему.
    """
    documents: int = Field(default=30, ge=1, description="сколько документов в выборке")
    per_document: Optional[int] = Field(
        default=None, ge=2,
        description="сколько рефератов на документ; пусто — все доступные")
    distinct_models: bool = Field(
        default=True, description="в набор — только рефераты разных моделей")
    source: Optional[str] = Field(default="480", description="фильтр корпуса")
    study_id: Optional[int] = Field(
        default=None,
        description="ограничить кандидатов выходами факторного исследования (§9); "
                    "при заданном — source не применяется")
    full: bool = Field(
        default=False,
        description="взять все документы и всех кандидатов исследования целиком")
    seed: int = Field(default=0, description="зерно отбора и порядка предъявления")


class ExpertStudyRequest(BaseModel):
    """Создание экспертного исследования: дизайн + состав экспертов."""
    label: Optional[str] = None
    kind: str = Field(default="rating", description="rating — оценки 1–5; ranking — упорядочение")
    design: SampleDesign = Field(default_factory=SampleDesign)
    ranking: RankingDesign = Field(default_factory=RankingDesign)
    experts: List[str] = Field(default_factory=list,
                               description="анонимные коды экспертов, напр. [\"Э1\",\"Э2\",\"Э3\"]")
    criteria: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="критерии оценивания; по умолчанию — батарея SummEval")
    defects: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="чек-лист дефектов (код, класс, формулировка); редактируется")


class ExpertStudyInfo(BaseModel):
    """Строка списка исследований."""
    study_id: int
    label: Optional[str] = None
    status: str
    kind: str = "rating"
    items_count: int = 0
    experts_count: int = 0
    ratings_count: int = 0
    design: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None


class ExpertStudyDetail(BaseModel):
    """Исследование целиком: дизайн, сводка выборки, эксперты и прогресс."""
    study: ExpertStudyInfo
    sample: Dict[str, Any] = Field(default_factory=dict)
    experts: List[Dict[str, Any]] = Field(default_factory=list)


class QuestionnaireImport(BaseModel):
    """Загрузка заполненной анкеты: текст файла целиком."""
    markdown: str = Field(min_length=1, description="содержимое .md-анкеты")
    expert: Optional[str] = Field(
        default=None,
        description="код эксперта; по умолчанию берётся из служебной метки файла")


class ExpertRatingRequest(BaseModel):
    """Оценка одной позиции одним экспертом (сохраняется по мере заполнения)."""
    expert: str
    item_id: int
    coherence: Optional[int] = Field(default=None, ge=1, le=5)
    consistency: Optional[int] = Field(default=None, ge=1, le=5)
    fluency: Optional[int] = Field(default=None, ge=1, le=5)
    relevance: Optional[int] = Field(default=None, ge=1, le=5)
    defects: List[str] = Field(default_factory=list)
    comment: Optional[str] = None


class ExpertRankingRequest(BaseModel):
    """Упорядочение набора рефератов документа одним экспертом (ranking).

    ``ranks`` — {cand_id: ранг}, 1 — лучший; одинаковый ранг двум кандидатам —
    ничья (равное качество).
    """
    expert: str
    item_id: int
    ranks: Dict[int, int] = Field(default_factory=dict,
                                  description="{cand_id: ранг}, 1 — лучший")
    comment: Optional[str] = None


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


# ── Загрузка документов в корпус (фича ingest) ───────────────────────────

class IngestScanRequest(BaseModel):
    """Предпросмотр загрузки из каталога на сервере (безопасный корень в конфиге)."""
    dir_path: str = Field(description="путь к каталогу с PDF (в пределах разрешённого корня)")
    with_tables: bool = Field(default=True, description="извлекать таблицы (инлайн Markdown)")


class IngestCommitItem(BaseModel):
    """Решение оператора по одному разобранному документу партии."""
    idx: int
    include: bool = True
    title: Optional[str] = Field(default=None, description="переопределить заголовок")
    text: Optional[str] = Field(
        default=None,
        description="правленый оператором текст → clean_text (иначе штатная очистка)")


class IngestCommitRequest(BaseModel):
    """Подтверждение загрузки: имя набора, тег и выбор документов."""
    source: str = Field(description="название набора (publications.source)")
    tag: Optional[str] = Field(default=None, description="научная область (tag)")
    items: List[IngestCommitItem] = Field(default_factory=list)


class IngestDetail(BaseModel):
    """Партия загрузки (манифест — в ``ingest.result``) + записанные документы."""
    ingest: "RunInfo"
    items: List["RunInfo"]


# ────────────────────────────────────────────────────────────────────────
# Страница «Данные»: обзор, выгрузка, уборка, браузер корпуса
# ────────────────────────────────────────────────────────────────────────

class DataOverview(BaseModel):
    """Счётчики по таблицам общей БД."""
    runs: Dict[str, Dict[str, int]] = Field(description="вид → статус → число")
    publications: Dict[str, int] = Field(description="source → число")
    abstracts: Dict[str, int] = Field(description="тип реферата → число")
    metrics: Dict[str, int] = Field(description="тип сравнения → число")
    keywords: Dict[str, int] = Field(description="author/extracted → число")


class RunsSelection(BaseModel):
    """Выделенные прогоны для выгрузки/удаления."""
    run_ids: List[int] = Field(min_length=1)


class RunsDeleteRequest(RunsSelection):
    """Удаление прогонов. Потомки (study→experiment→item) уходят каскадом.

    ``with_results`` — снести также МАШИННЫЕ рефераты этих прогонов и их
    метрики (авторские рефераты недостижимы: ограничение в SQL).
    ``dry_run`` — только посчитать, ничего не удаляя.
    """
    with_results: bool = Field(
        default=False,
        description="также удалить машинные рефераты (abstracts) и их метрики")
    dry_run: bool = Field(default=True, description="только предпросмотр")


class PublicationsDeleteRequest(BaseModel):
    """Удаление публикаций, созданных порталом (source='portal').

    Корпус исследования (480/17k) удалить нельзя — ограничение в SQL; такие id
    возвращаются в ``protected`` и пропускаются.
    """
    publication_ids: List[int] = Field(min_length=1)
    dry_run: bool = Field(default=True, description="только предпросмотр")


class DeletePreview(BaseModel):
    """Что будет удалено (dry_run) либо что удалено (после применения)."""
    dry_run: bool
    runs: int = 0
    runs_by_kind: Dict[str, int] = Field(default_factory=dict)
    abstracts: int = 0
    metrics: int = 0
    keywords: int = 0
    publications: int = 0
    protected: int = Field(
        default=0, description="пропущено защищённых записей (корпус)")


class AbstractInfo(BaseModel):
    id: int
    abstract_type: str
    text: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    keywords_config: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None


class KeywordInfo(BaseModel):
    word: str
    source: str
    weight: Optional[float] = None
    method: Optional[str] = None


class MetricInfo(BaseModel):
    comparison_type: str
    metric_name: str
    metric_value: float
    abstract_id: Optional[int] = None
    compared_with_abstract_id: Optional[int] = None


class PublicationDetail(BaseModel):
    """Карточка документа корпуса (браузер данных).

    Списки ОГРАНИЧЕНЫ (документ накапливает результаты всех прогонов — сотни
    рефератов и тысячи метрик): рефераты — свежие сверху, метрики — только
    показанных рефератов, извлечённые термины — топ по весу внутри метода.
    Поля ``*_total`` дают полные числа, чтобы UI показывал «X из Y».
    """
    id: int
    title: str
    source: Optional[str] = None
    tag: Optional[str] = None
    full_text: Optional[str] = None
    clean_text: Optional[str] = None
    keywords: List[KeywordInfo] = Field(default_factory=list)
    abstracts: List[AbstractInfo] = Field(default_factory=list)
    metrics: List[MetricInfo] = Field(default_factory=list)
    abstracts_total: int = 0
    metrics_total: int = 0
    keywords_total: int = 0
    deletable: bool = Field(
        description="можно ли удалить через портал (только source='portal')")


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


class ErrorResponse(BaseModel):
    """Тело любой ошибки портала: FastAPI отдаёт единственное поле `detail`."""
    detail: str = Field(
        description="Человекочитаемая причина отказа (русский язык)",
        examples=["Прогон 42 не найден"])


class HealthResponse(BaseModel):
    """Собственный health портала (быстрый, без опроса соседей)."""
    status: str
    version: str
    db: Literal["configured", "not_configured"]
