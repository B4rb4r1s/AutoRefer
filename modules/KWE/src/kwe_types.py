"""
Core data structures for keyword extraction
"""
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel, ConfigDict, Field


@dataclass
class Token:
    """Single token with linguistic information"""
    text: str
    lemma: str
    pos: str  # UPOS tag
    start_char: int
    end_char: int
    sent_id: int
    token_id: int
    is_stopword: bool = False
    is_abbr: bool = False
    contains_hyphen: bool = False
    head: Optional[int] = None  # Index of head token (-1 for root)
    dep_rel: Optional[str] = None  # Dependency relation
    
    def __hash__(self):
        return hash((self.text, self.start_char, self.end_char))


@dataclass
class Candidate:
    """Keyword/keyphrase candidate"""
    tokens: List[Token]
    canonical_lemmas: List[str]
    normalized_surface: str
    origin: Set[str] = field(default_factory=set)
    features: Dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    
    @property
    def length(self) -> int:
        return len(self.tokens)
    
    @property
    def lemma_key(self) -> str:
        """Unique key based on lemmas for deduplication"""
        return " ".join(self.canonical_lemmas)
    
    @property
    def text_span(self) -> tuple:
        """Character span in original text"""
        if not self.tokens:
            return (0, 0)
        return (self.tokens[0].start_char, self.tokens[-1].end_char)


@dataclass
class Document:
    """Input document"""
    doc_id: str
    text: str
    meta: Dict = field(default_factory=dict)


class ExtractRequest(BaseModel):
    """Запрос на извлечение ключевых терминов из одного документа."""
    doc_id: Optional[str] = Field(
        default=None,
        description="Идентификатор документа; если не задан — генерируется UUID")
    text: str = Field(
        description="Текст документа (русскоязычный научный текст)")
    method: str = Field(
        default="dep_tree",
        description="Метод извлечения (перечень — GET /methods); "
                    "по умолчанию основной: обход дерева зависимостей")
    top_k: Optional[int] = Field(
        default=None, ge=1,
        description="Сколько терминов вернуть; для бейзлайнов по умолчанию 20, "
                    "для dep_tree — все прошедшие порог")
    params: Optional[Dict] = Field(
        default=None,
        description="Параметры выбранного метода (описания — GET /methods); "
                    "для dep_tree — любые переопределения ExtractionConfig")
    meta: Optional[Dict] = Field(
        default=None, description="Произвольные метаданные документа")
    config_overrides: Optional[Dict] = Field(
        default=None,
        description="ЛЕГАСИ-синоним params для метода dep_tree "
                    "(сохранён для обратной совместимости); "
                    "при конфликте приоритет у params")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "doc_id": "example_001",
        "text": "Автоматическое реферирование научных публикаций опирается "
                "на извлечение ключевых терминов из дерева синтаксических "
                "зависимостей предложения.",
        "method": "dep_tree",
        "top_k": 10,
    }]})


class KeywordOutput(BaseModel):
    """Один извлечённый термин ранжированного списка."""
    surface_form: str = Field(
        description="Поверхностная форма термина, как в тексте")
    normalized_surface_form: str = Field(
        description="Нормализованная форма: для основного метода — "
                    "согласованный им. падеж (главное слово в начальной "
                    "форме, определения согласованы); для бейзлайнов = термин")
    canonical_lemma_form: List[str] = Field(
        description="Леммы токенов термина (ключ дедупликации)")
    tokens: List[Dict] = Field(
        description="Токены термина: text, lemma, pos (UPOS), start, end")
    origin: List[str] = Field(
        description="Источники кандидата: dep (обход дерева), single, "
                    "chunk, ngram")
    score: float = Field(
        description="Итоговая оценка ранжирования в [0, 1] "
                    "(взвешенная сумма признаков)")
    features: Dict[str, float] = Field(
        description="Значения признаков: tf, tfidf, c_value, textrank, "
                    "position и их нормализации *_norm")


class ExtractionOutput(BaseModel):
    """Результат извлечения: ранжированный список терминов + метаданные."""
    doc_id: str = Field(description="Идентификатор документа из запроса")
    keywords: List[KeywordOutput] = Field(
        description="Термины, отсортированные по убыванию score")
    processing_meta: Dict = Field(
        description="Метаданные обработки: time_seconds, total_candidates, "
                    "used_models")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "doc_id": "example_001",
        "keywords": [{
            "surface_form": "извлечение ключевых терминов",
            "normalized_surface_form": "извлечение ключевых терминов",
            "canonical_lemma_form": ["извлечение", "ключевой", "термин"],
            "tokens": [],
            "origin": ["dep"],
            "score": 0.59,
            "features": {"tfidf": 1.95, "c_value": 2.41,
                         "textrank": 0.098, "position": 0.82},
        }],
        "processing_meta": {"time_seconds": 2.1, "total_candidates": 45,
                            "used_models": {"parser": "stanza-ru"}},
    }]})


class BulkResponse(BaseModel):
    """Результат пакетного извлечения по списку текстов."""
    results: List[ExtractionOutput] = Field(
        description="Результаты в порядке следования запросов")
    total: int = Field(description="Число обработанных документов")


class MethodParam(BaseModel):
    """Описание параметра метода извлечения."""
    name: str
    type: str
    default: Optional[object] = None
    description: str


class MethodInfo(BaseModel):
    """Описание метода извлечения в реестре."""
    name: str = Field(description="Идентификатор (значение `method` в /extract)")
    title: str = Field(description="Человекочитаемое название")
    description: str = Field(description="Краткое описание алгоритма")
    available: bool = Field(description="Доступен ли метод в этом окружении")
    unavailable_reason: Optional[str] = Field(
        default=None, description="Причина недоступности (если available=false)")
    default: bool = Field(description="Метод по умолчанию")
    params: List[MethodParam] = Field(
        default_factory=list, description="Параметры метода (ключи `params`)")


class MethodsResponse(BaseModel):
    """Перечень методов извлечения (GET /methods)."""
    methods: List[MethodInfo]
    default: str = Field(description="Имя метода по умолчанию")


class BatchRequest(BaseModel):
    """Запуск пакетной обработки выборки корпуса из БД (бриф §5)."""
    methods: List[str] = Field(
        default=["dep_tree"], min_length=1,
        description="Методы извлечения (перечень — GET /methods)")
    source: Optional[str] = Field(
        default="480",
        description="Фильтр publications.source; целевой корпус — '480'")
    tag: Optional[str] = Field(default=None, description="Фильтр publications.tag")
    top_k: Optional[int] = Field(
        default=20, ge=1, description="Терминов на публикацию")
    params: Optional[Dict] = Field(
        default=None, description="Параметры метода (для dep_tree — "
                                  "переопределения ExtractionConfig)")
    overwrite: bool = Field(
        default=False,
        description="Перезаписывать уже извлечённые термины метода; иначе "
                    "публикации с существующими терминами пропускаются")
    limit: Optional[int] = Field(
        default=None, ge=1,
        description="Подвыборка: обработать только первые N публикаций")
    dsn: Optional[str] = Field(
        default=None,
        description="Явный DSN PostgreSQL (уважается строго); по умолчанию — "
                    "авторежим data/db.py (удалённая БД, при недоступности "
                    "локальная)")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "methods": ["dep_tree", "yake"],
        "source": "480",
        "top_k": 20,
        "limit": 5,
    }]})


class BatchStatus(BaseModel):
    """Статус задачи пакетной обработки."""
    task_id: str
    status: str = Field(description="pending | running | done | failed | cancelled")
    methods: List[str]
    source: Optional[str] = None
    tag: Optional[str] = None
    top_k: Optional[int] = None
    overwrite: bool = False
    limit: Optional[int] = None
    total: int = Field(description="План: публикаций × методов")
    processed: int = Field(description="Успешно обработано и записано")
    skipped: int = Field(description="Пропущено (уже есть термины / пустой текст)")
    failed: int = Field(description="Ошибок извлечения (пропущены)")
    methods_done: List[str] = Field(default_factory=list)
    current: Optional[Dict] = Field(
        default=None, description="Текущая позиция: method, publication_id")
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class BatchStartResponse(BaseModel):
    """Ответ на запуск пакетной задачи."""
    task_id: str
    status: str


class EvaluationRequest(BaseModel):
    """Оценка методов извлечения против авторских КС (бриф §6)."""
    methods: Optional[List[str]] = Field(
        default=None,
        description="Какие методы оценивать; по умолчанию — все, чьи "
                    "термины найдены в БД для выборки (наборы готовит /batch)")
    source: Optional[str] = Field(default="480",
                                  description="Фильтр publications.source")
    tag: Optional[str] = Field(default=None, description="Фильтр publications.tag")
    limit: Optional[int] = Field(default=None, ge=1,
                                 description="Только первые N публикаций выборки")
    match_mode: str = Field(
        default="lemma",
        description="Режим совпадения: exact | lemma | partial")
    k_values: List[int] = Field(
        default=[5, 10, 20], min_length=1,
        description="Значения k для P@k / R@k / F1@k")
    export: List[str] = Field(
        default=["csv"],
        description="Форматы экспорта таблицы: csv | markdown | latex "
                    "(пустой список — без файлов)")
    dsn: Optional[str] = Field(
        default=None, description="Явный DSN PostgreSQL (уважается строго)")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "source": "480", "limit": 50, "match_mode": "lemma",
        "k_values": [5, 10, 20], "export": ["csv", "markdown"],
    }]})


class MethodEvaluationResult(BaseModel):
    """Метрики одного метода (макроусреднение по документам выборки)."""
    method: str
    match_mode: str
    num_documents: int = Field(description="Документов в базе сравнения")
    docs_covered: int = Field(
        description="Документов с терминами метода (пустые считаются нулями)")
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    f1_at_k: Dict[int, float]
    map: float = Field(description="Mean Average Precision")
    coverage: float = Field(
        description="Доля авторских КС, покрытых полным списком терминов "
                    "метода (формальное определение — README)")


class EvaluationResponse(BaseModel):
    """Сводная таблица «метод × метрика» по выборке корпуса."""
    created: str
    source: Optional[str] = None
    tag: Optional[str] = None
    limit: Optional[int] = None
    match_mode: str
    k_values: List[int]
    num_documents: int = Field(
        description="Публикаций выборки с авторскими КС (база сравнения)")
    methods_found_in_db: List[str]
    missing_methods: List[str] = Field(
        description="Запрошенные методы без терминов в БД (сначала /batch)")
    results: List[MethodEvaluationResult] = Field(
        description="Отсортировано по F1 на максимальном k")
    export_files: List[str] = Field(
        default_factory=list, description="Сохранённые файлы таблицы")


class BatchListResponse(BaseModel):
    """Список задач пакетной обработки (в памяти процесса)."""
    tasks: List[BatchStatus]


class AblationConfigInput(BaseModel):
    """Одна конфигурация абляции: имя + переключатели компонентов."""
    name: str = Field(description="Название строки в таблице результатов")
    use_dep_candidates: bool = Field(
        default=True, description="Генерация кандидатов обходом дерева")
    use_single_candidates: bool = Field(
        default=True, description="Кандидаты — одиночные существительные")
    use_ngram_candidates: bool = Field(
        default=True, description="Кандидаты — n-граммы")
    normalize_phrases: bool = Field(
        default=True, description="Нормализация формы к им. падежу")
    isolates: str = Field(default="", description="Что изолирует (для таблицы)")


class AblationRequest(BaseModel):
    """Запуск абляционного исследования (бриф §4, фон)."""
    configs: Optional[List[AblationConfigInput]] = Field(
        default=None,
        description="Конфигурации; по умолчанию — 4 канонических пресета")
    source: Optional[str] = Field(default="480", description="Фильтр source")
    tag: Optional[str] = Field(default=None, description="Фильтр tag")
    limit: Optional[int] = Field(default=None, ge=1,
                                 description="Только первые N публикаций выборки")
    top_k: Optional[int] = Field(default=20, ge=1, description="Терминов на документ")
    match_mode: str = Field(default="lemma",
                            description="Режим совпадения: exact|lemma|partial")
    k_values: List[int] = Field(default=[5, 10, 20], min_length=1)
    export: List[str] = Field(default=["csv"],
                              description="Форматы: csv|markdown|latex")
    dsn: Optional[str] = Field(default=None, description="Явный DSN (строго)")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "source": "480", "limit": 30, "match_mode": "lemma",
        "k_values": [5, 10, 20], "export": ["csv", "markdown"],
    }]})


class AblationConfigResult(BaseModel):
    """Метрики одной конфигурации (макроусреднение по выборке)."""
    method: str = Field(description="Имя конфигурации")
    isolates: str = ""
    num_documents: int
    docs_covered: int
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    f1_at_k: Dict[int, float]
    map: float
    coverage: float


class AblationStatus(BaseModel):
    """Статус и результат задачи абляции."""
    task_id: str
    status: str = Field(description="pending|running|done|failed|cancelled")
    configs: List[str]
    source: Optional[str] = None
    tag: Optional[str] = None
    limit: Optional[int] = None
    match_mode: str
    k_values: List[int]
    total: int = Field(description="План: конфигураций × документов")
    processed: int
    num_documents: int
    current: Optional[Dict] = None
    error: Optional[str] = None
    results: List[AblationConfigResult] = Field(
        default_factory=list, description="Таблица «конфигурация × метрика»")
    export_files: List[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class AblationStartResponse(BaseModel):
    task_id: str
    status: str


class AblationListResponse(BaseModel):
    tasks: List[AblationStatus]


class OriginRequest(BaseModel):
    """Анализ вклада стратегий по origin (ответ на M1, фон)."""
    source: Optional[str] = Field(default="480", description="Фильтр source")
    tag: Optional[str] = Field(default=None, description="Фильтр tag")
    limit: Optional[int] = Field(default=None, ge=1,
                                 description="Только первые N публикаций")
    top_k: int = Field(default=20, ge=1,
                       description="top-k для варианта «доставлено»")
    match_modes: List[str] = Field(
        default=["exact", "lemma", "partial"], min_length=1,
        description="Режимы совпадения (считаются в одном прогоне)")
    export: List[str] = Field(default=["csv"],
                              description="Форматы: csv|markdown")
    dsn: Optional[str] = Field(default=None, description="Явный DSN (строго)")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "source": "480", "limit": 100, "top_k": 20,
        "match_modes": ["exact", "lemma", "partial"], "export": ["csv"],
    }]})


class OriginModeResult(BaseModel):
    """Вклад по origin для одного режима совпадения."""
    match_mode: str
    generative: Dict = Field(description="Весь пул кандидатов (без разбавления)")
    delivered: Dict = Field(description="Только выданные top-k")


class OriginStatus(BaseModel):
    """Статус и таблица вклада стратегий."""
    task_id: str
    status: str = Field(description="pending|running|done|failed|cancelled")
    source: Optional[str] = None
    tag: Optional[str] = None
    limit: Optional[int] = None
    top_k: int
    match_modes: List[str]
    total: int
    processed: int
    num_documents: int
    current: Optional[Dict] = None
    error: Optional[str] = None
    results: List[OriginModeResult] = Field(default_factory=list)
    export_files: List[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class OriginStartResponse(BaseModel):
    task_id: str
    status: str


class OriginListResponse(BaseModel):
    tasks: List[OriginStatus]


class ErrorResponse(BaseModel):
    """Тело любой ошибки сервиса: FastAPI отдаёт единственное поле `detail`."""
    detail: str = Field(
        description="Человекочитаемая причина отказа (русский язык)",
        examples=["Неизвестный метод 'rake2'; доступные: ['dep_tree', 'yake']"])


class ServiceInfo(BaseModel):
    """Информация о сервисе (корневой эндпоинт)."""
    service: str
    version: str
    status: str


class HealthResponse(BaseModel):
    """Ответ проверки готовности."""
    status: str = Field(description="healthy — процесс жив")
    service: str
    models_loaded: bool = Field(
        description="Инициализирован ли пайплайн извлечения")


class KEError(Exception):
    """Base exception for keyword extraction errors"""
    pass