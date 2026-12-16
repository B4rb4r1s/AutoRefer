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

from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

RunKind = Literal["single", "experiment", "experiment_item", "calibration",
                  "study", "ingest", "ingest_item"]
RunStatusName = Literal["pending", "running", "done", "error", "cancelled", "interrupted"]
PromptText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class RunPrompts(BaseModel):
    """Промпты на весь прогон."""

    system: Optional[PromptText] = Field(default=None, description="Пользовательская системная инструкция")
    user: Optional[PromptText] = Field(default=None, description="Дополнительные требования к реферату")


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
    k: Optional[int] = Field(default=None, ge=5, le=30, description="число терминов в промпте")
    temperature: Optional[float] = Field(default=None, ge=0.1, le=0.9, description="τ — температура генерации")
    user_template: Optional[str] = None
    target_words: Optional[int] = Field(default=None, ge=50, description="s — целевая длина, слов")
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

    selection_strategy: Literal["R0", "R1"] = "R0"
    max_generation_requests: Optional[int] = Field(default=None, ge=0)
    seed: Optional[int] = None
    repeat: int = Field(default=0, ge=0)

    # Генерация (KGS).
    model: Optional[str] = Field(default=None, description="модель генерации (GET /api/kgs/models)")
    backend: Optional[str] = Field(
        default=None,
        description="бэкенд KGS: transformers | ollama | openrouter (облако) | dummy")
    theta0: Optional[Theta0] = Field(
        default=None,
        description="стартовые параметры генерации θ₀; незаданные поля — значения по умолчанию KGS")
    prompts: Optional[RunPrompts] = Field(default=None, description="Промпты на весь прогон")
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
    terms: TermsSource = Field(
        default_factory=TermsSource,
        description="источник ключевых терминов (метод KWE и параметры); используется при use_keywords=true")

    # Диагностика (TSM, через KGS). Нужен для lang=ru; для lang=en диагноза нет.
    expected_encoder: Optional[str] = None
    expected_revision: Optional[str] = None
    profile_id: Optional[str] = Field(default=None, description="калибровочный профиль TSM (обязателен для lang=ru)")

    # Предобработка нового текста (data/preprocessing.py TextCleaner).
    clean: bool = Field(default=False, description="применить очистку к переданному тексту")

    @model_validator(mode="after")
    def _profile_for_ru(self) -> "RunConfig":
        if self.lang == "ru" and not self.profile_id:
            raise ValueError("profile_id обязателен для lang=ru (диагностика TSM)")
        return self


class RunDocument(BaseModel):
    """Источник документа для одиночного прогона."""
    text: Optional[str] = Field(default=None, description="текст документа (новая публикация)")
    title: Optional[str] = Field(default=None, description="заголовок новой публикации")
    publication_id: Optional[int] = Field(default=None, description="существующая публикация из БД")

    @model_validator(mode="after")
    def _one_source(self) -> "RunDocument":
        has_text = bool(self.text and self.text.strip())
        if has_text == (self.publication_id is not None):
            raise ValueError("нужно ровно одно из: непустой text ИЛИ publication_id")
        return self


class RunRequest(RunDocument):
    """Одиночный прогон с полной конфигурацией."""
    config: RunConfig = Field(description="конфигурация прогона")
    aspects: Optional[List[str]] = Field(
        default=None,
        description="Список предметных областей для генерации аспектных рефератов. "
                    "Если указан, для каждого аспекта будет создан отдельный реферат. "
                    "None или пустой список — обычный реферат без аспектов")


class UserConfiguration(BaseModel):
    """Последняя опубликованная конфигурация пользовательского интерфейса."""
    config: Optional[RunConfig] = None
    updated_at: Optional[datetime] = None


class UserRunRequest(RunDocument):
    """Прогон с опубликованной конфигурацией и пользовательскими параметрами."""
    model_config = ConfigDict(extra="forbid")

    target_words: Optional[int] = Field(default=None, ge=50, description="Целевая длина в словах")
    temperature: Optional[float] = Field(
        default=None, ge=0.1, le=0.9, description="Начальная температура генерации")
    t_max: Optional[int] = Field(default=None, ge=1, description="Максимальный бюджет итераций")
    aspect: Optional[Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=255,
    )]] = Field(default=None, description="Предметная область для аспектного реферата")
    prompts: Optional[RunPrompts] = Field(default=None, description="Личные промпты для этого прогона")

    def resolve(self, config: RunConfig) -> RunRequest:
        """Собрать снимок настроек, сохранив параметры разработчика."""
        updates: dict[str, Any] = {}
        theta_updates = {
            name: value for name, value in (
                ("target_words", self.target_words),
                ("temperature", self.temperature),
            ) if value is not None
        }
        if theta_updates:
            theta = config.theta0 or Theta0()
            updates["theta0"] = theta.model_copy(update=theta_updates)
        if config.lang == "ru" and config.use_feedback:
            updates["t_max"] = self.t_max or config.t_max or 5
        if self.prompts is not None:
            base = config.prompts.model_dump(exclude_none=True) if config.prompts else {}
            updates["prompts"] = RunPrompts(**{**base, **self.prompts.model_dump(exclude_none=True)})
        return RunRequest(
            text=self.text, title=self.title, publication_id=self.publication_id,
            config=config.model_copy(update=updates),
            aspects=[self.aspect] if self.aspect is not None else None,
        )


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
    config: RunConfig = Field(description="конфигурация, общая для всех документов выборки")
    selection: CorpusSelection = Field(
        default_factory=CorpusSelection,
        description="выборка документов; по умолчанию — корпус 480 целиком")


class FactorialDesign(BaseModel):
    """Факторный дизайн (§9): оси перебора — списки уровней.

    Ось с непустым списком варьируется; пустая/None — берётся из ``base``.
    Итоговая сетка — декартово произведение всех варьируемых осей. Имена осей
    совпадают с полями RunConfig (флаги режима, модель/бэкенд, θ0, T_max,
    источник терминов, профиль).
    """
    use_keywords: Optional[List[bool]] = Field(
        default=None, description="уровни флага «с ключевыми терминами», напр. [false, true]")
    use_feedback: Optional[List[bool]] = Field(
        default=None, description="уровни флага итерационной генерации")
    revise: Optional[List[bool]] = Field(default=None, description="уровни флага ревизии")
    model: Optional[List[str]] = Field(
        default=None,
        description="модели генерации (бэкенд — из base); для смешения бэкендов — model_backend")
    backend: Optional[List[Optional[str]]] = Field(
        default=None, description="бэкенды генерации (модель по умолчанию каждого)")
    # Независимые оси model × backend дали бы невалидные комбинации (модель
    # принадлежит своему бэкенду) — поэтому пары задаются одним уровнем.
    model_backend: Optional[List[str]] = Field(
        default=None,
        description="пары «бэкенд|модель», напр. \"ollama|qwen3:8b\", "
                    "\"openrouter|deepseek/deepseek-chat-v3-0324:free\"; уровень задаёт "
                    "бэкенд и модель разом — так сравниваются локальные и облачные модели")
    think: Optional[List[Optional[bool]]] = Field(
        default=None,
        description="уровни режима размышления: null — по умолчанию KGS, false, true")
    num_ctx: Optional[List[Optional[int]]] = Field(
        default=None, description="уровни контекстного окна: null — максимум модели, иначе токены")
    profile_id: Optional[List[str]] = Field(default=None, description="калибровочные профили TSM")
    terms_method: Optional[List[str]] = Field(
        default=None, description="методы извлечения терминов KWE (GET /api/kwe/methods)")
    repeat: Optional[List[int]] = None
    selection_strategy: Optional[List[Literal["R0", "R1"]]] = None
    t_max: Optional[List[int]] = Field(default=None, description="бюджеты итераций")
    instruction: Optional[List[str]] = Field(default=None, description="инструкции ι (id реестра KGS)")
    fmt: Optional[List[str]] = Field(default=None, description="форматы подачи терминов f")
    k: Optional[List[int]] = Field(default=None, description="числа терминов в промпте")
    temperature: Optional[List[float]] = Field(default=None, description="температуры τ")
    target_words: Optional[List[int]] = Field(default=None, description="целевые длины s, слов")

    def factors(self) -> Dict[str, list]:
        """Только варьируемые оси (непустые списки уровней)."""
        return {k: v for k, v in self.model_dump().items() if v}


class StudyRequest(BaseModel):
    """Запуск факторного перебора над подвыборкой корпуса (§9)."""
    base: RunConfig = Field(description="фиксированная конфигурация; оси дизайна её перекрывают")
    design: FactorialDesign = Field(
        default_factory=FactorialDesign,
        description="оси перебора; сетка — декартово произведение непустых осей")
    selection: CorpusSelection = Field(
        default_factory=CorpusSelection, description="выборка документов, общая для всех конфигураций")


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
    run_id: int = Field(description="номер прогона: по нему опрашивать GET /api/runs/{run_id}")
    status: RunStatusName = Field(default="pending", description="начальный статус")


class RunInfo(BaseModel):
    """Строка portal_runs: состояние/конфигурация/результат прогона."""
    run_id: int = Field(description="номер прогона")
    kind: RunKind = Field(
        description="вид: single · experiment · experiment_item · study · calibration · "
                    "ingest · ingest_item")
    status: RunStatusName = Field(
        description="pending · running · done · error · cancelled · interrupted "
                    "(прерван перезапуском портала)")
    parent_id: Optional[int] = Field(
        default=None,
        description="родительский прогон: эксперимент для документа, исследование для эксперимента")
    publication_id: Optional[int] = Field(default=None, description="публикация, над которой прогон")
    config: Dict[str, Any] = Field(description="полная конфигурация запуска (провенанс)")
    result: Optional[Dict[str, Any]] = Field(
        default=None,
        description="итог; для документного прогона — summary, class, q, z, iterations, "
                    "stop_reason, keywords, abstract_id, timings, trajectory; для "
                    "эксперимента — агрегаты (total, processed, failed, mean_q, share_c1, by_class)")
    progress: Optional[Dict[str, Any]] = Field(
        default=None,
        description="ход выполнения: шаг (step) у документного прогона, счётчики у пакетных")
    error: Optional[str] = Field(default=None, description="причина сбоя при status=error")
    created_at: Optional[str] = Field(default=None, description="время создания (ISO 8601)")
    started_at: Optional[str] = Field(default=None, description="время начала выполнения")
    finished_at: Optional[str] = Field(default=None, description="время завершения")


class RunList(BaseModel):
    """Страница списка прогонов."""
    total: int = Field(description="сколько прогонов подходит под фильтр (без учёта limit/offset)")
    items: List[RunInfo] = Field(description="прогоны страницы, новые сверху")


class ExperimentDetail(BaseModel):
    """Эксперимент (родительский прогон) + его элементы по документам."""
    experiment: "RunInfo" = Field(description="сам эксперимент: конфигурация, прогресс, агрегаты")
    items: List["RunInfo"] = Field(description="прогоны по документам выборки")


class StudyDetail(BaseModel):
    """Исследование (факторный перебор) + его конфигурации-эксперименты."""
    study: "RunInfo" = Field(
        description="само исследование; в result.rows — сводка «бэкенд × модель × режим»")
    experiments: List["RunInfo"] = Field(description="эксперименты — по одному на конфигурацию сетки")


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

class CorpusCoverage(BaseModel):
    source: Optional[str] = None
    with_abstracts: int
    without_abstracts: int


class DataOverview(BaseModel):
    """Счётчики по таблицам общей БД."""
    runs: Dict[str, Dict[str, int]] = Field(description="вид → статус → число")
    publications: Dict[str, int] = Field(description="source → число")
    abstracts: Dict[str, int] = Field(description="тип реферата → число")
    metrics: Dict[str, int] = Field(description="тип сравнения → число")
    keywords: Dict[str, int] = Field(description="author/extracted → число")
    coverage: List[CorpusCoverage] = Field(default_factory=list)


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
    aspect: Optional[str] = None
    run_id: Optional[int] = None
    q: Optional[float] = None
    diagnostic_class: Optional[str] = None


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


class PublicationText(BaseModel):
    """Заголовок и исходный текст публикации."""
    title: str = Field(description="заголовок публикации")
    text: str = Field(description="исходный текст, при его отсутствии — очищенный текст")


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
    id: int = Field(description="номер публикации (publication_id)")
    title: str = Field(description="заголовок")
    tag: Optional[str] = Field(default=None, description="тег (научная область)")
    source: Optional[str] = Field(default=None, description="набор: 480, 17k, portal и др.")
    chars: Optional[int] = Field(default=None, description="длина текста, символов")
    has_clean: bool = Field(default=False, description="есть очищенный текст")
    has_author_abstract: bool = Field(default=False, description="есть авторский реферат")


class PublicationList(BaseModel):
    """Страница списка публикаций."""
    total: int = Field(description="сколько публикаций подходит под фильтр")
    items: List[PublicationInfo] = Field(description="публикации страницы")


class CatalogPublication(BaseModel):
    id: int
    title: str
    source: Optional[str] = None
    tag: Optional[str] = None
    machine_abstracts_count: int


class PublicationCatalog(BaseModel):
    total: int
    items: List[CatalogPublication]


class CatalogFilters(BaseModel):
    sources: List[str]
    tags: List[str]


class LoadModelRequest(BaseModel):
    """Прокси выбора модели: portal модели не грузит, зовёт KGS /load_model."""
    model: str = Field(description="идентификатор модели; для ollama — тег, веса скачиваются при отсутствии")
    backend: Optional[str] = Field(
        default=None, description="transformers | ollama | openrouter | dummy")


class ServiceStatus(BaseModel):
    """Индикатор доступности одного сервиса (§7)."""
    status: Literal["ok", "unavailable", "error", "dummy", "not_configured"] = Field(
        description="ok — работает; dummy — клиент-заглушка; unavailable — не отвечает; "
                    "error — отвечает с ошибкой; not_configured — не задано подключение")
    url: Optional[str] = Field(default=None, description="опрошенный адрес")
    latency_ms: Optional[float] = Field(default=None, description="время отклика, мс")
    detail: Optional[str] = Field(default=None, description="пояснение (текст ошибки)")


class ServicesResponse(BaseModel):
    """Индикаторы всех зависимостей портала."""
    kwe: ServiceStatus = Field(description="KWE — извлечение терминов")
    kgs: ServiceStatus = Field(description="KGS — генерация рефератов")
    tsm: ServiceStatus = Field(description="TSM — диагностика и калибровка")
    db: ServiceStatus = Field(description="база данных")


class ErrorResponse(BaseModel):
    """Тело любой ошибки портала: FastAPI отдаёт единственное поле `detail`."""
    detail: str = Field(
        description="Человекочитаемая причина отказа (русский язык)",
        examples=["Прогон 42 не найден"])


class HealthResponse(BaseModel):
    """Собственный health портала (быстрый, без опроса соседей)."""
    status: str = Field(description="ok, если процесс жив")
    version: str = Field(description="версия портала")
    db: Literal["configured", "not_configured"] = Field(
        description="задан ли DB_DSN (не факт соединения — его проверяет GET /api/services)")
