"""schemas.py — pydantic-контракт API KGS (бриф §5, §6).

Минимум полей, синхронные запросы/ответы. Это финальный контракт Ф0.

Ключевые решения контракта:
- θ = (k, f, ι, τ, s) с областью Θ (бриф §2). Поле `class` в ответах
  сериализуется через алиас (совместимо с ответом TSM /diagnose).
- Режимы E1–E5 (бриф §5) — это ПРЕСЕТЫ поверх трёх независимых флагов
  (`use_keywords`, `use_feedback`, `revise`). Флаги можно задавать вручную;
  явные значения перекрывают пресет (см. modes.py).
- z / class / q приходят от TSM — KGS их НЕ считает (бриф §1).
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .registries import FORMAT_IDS, INSTRUCTION_IDS

# Семь диагностических классов (владелец — TSM, бриф §1).
DiagClass = Literal["c1", "c2", "c3", "c4", "c5", "c6", "c7"]
# Пресеты режимов генерации (бриф §5).
RunMode = Literal["E1", "E2", "E3", "E4", "E5"]
# Бэкенды генерации (Ф1/Ф1.5); выбираются на запрос. `openrouter` — облачный
# OpenAI-совместимый API (перечень должен совпадать с `generator._BACKENDS`).
Backend = Literal["transformers", "ollama", "openrouter", "dummy"]


class ErrorResponse(BaseModel):
    """Тело любой ошибки сервиса: FastAPI отдаёт единственное поле `detail`."""
    detail: str = Field(
        description="Человекочитаемая причина отказа (русский язык)",
        examples=["Генератор: модель вернула пустой ответ"])


# ── Диагностика (зеркало ответа TSM /diagnose) ───────────────────────────
class ZScores(BaseModel):
    """z-отклонения относительно калибровочного профиля (из TSM)."""
    lex: float
    sem: float
    comp: float


class RawMetrics(BaseModel):
    """Сырые базовые метрики (из TSM, для прозрачности траектории)."""
    lex: float
    sem: float
    comp: float


# ── Вектор управляющих параметров θ (бриф §2) ────────────────────────────
class Theta(BaseModel):
    """θ = (k, f, ι, τ, s). Границы Θ проверяются здесь; политика их держит
    через clamping (policy.clamp_theta)."""

    instruction: str = "INSTR_NEUTRAL"   # ι — ключ реестра инструкций
    fmt: str = "FMT_LIST"                # f — ключ реестра форматов
    k: int = Field(default=15, ge=5, le=30)          # число терминов
    temperature: float = Field(default=0.3, ge=0.1, le=0.9)  # τ
    # s — целевая длина в словах; None → берётся дефолт инструкции.
    target_words: Optional[int] = Field(default=None, ge=50)
    # Пользовательские переопределения (только для стартового θ0; при коррекции
    # политика использует штатные реестры). instruction_text — сырой текст
    # системной инструкции вместо ключа; format_template — шаблон блока терминов
    # с плейсхолдером {keywords} (иначе — штатный формат f).
    instruction_text: Optional[str] = None
    format_template: Optional[str] = None
    # user_template — сырой текст пользовательского сообщения вместо штатной
    # «шапки» запроса. Плейсхолдеры {target_words} и {document} подставляются;
    # если {document} не упомянут, текст статьи дописывается в конец. Действует
    # только в однопроходной сборке (build_prompt); режим ревизии (E5) всегда
    # использует свою штатную «шапку».
    user_template: Optional[str] = None

    @field_validator("instruction")
    @classmethod
    def _check_instruction(cls, v: str) -> str:
        if v not in INSTRUCTION_IDS:
            raise ValueError(f"instruction {v!r} не из реестра {INSTRUCTION_IDS}")
        return v

    @field_validator("fmt")
    @classmethod
    def _check_fmt(cls, v: str) -> str:
        if v not in FORMAT_IDS:
            raise ValueError(f"fmt {v!r} не из реестра {FORMAT_IDS}")
        return v


# ── /summarize (однопроходное реферирование = одна итерация) ──────────────
class SummarizeRequest(BaseModel):
    """Вход /summarize (бриф §6): d, K, θ, profile_id."""
    model_config = ConfigDict(protected_namespaces=())

    original_text: str = Field(min_length=1)        # d
    keywords: List[str] = Field(default_factory=list)  # K, по убыванию веса
    # Профиль калибровки TSM: нужен для диагностики (lang=ru). Для lang=en
    # диагноза нет — профиль необязателен.
    profile_id: Optional[str] = None
    # Язык реферирования: ru (диагноз TSM) | en (однопроходно, без диагноза).
    lang: Literal["ru", "en"] = "ru"
    theta: Optional[Theta] = None                    # θ (None → θ0 из конфига)
    model: Optional[str] = None                      # какую загруженную модель
    backend: Optional[Backend] = None                # бэкенд (None → дефолт сервиса)
    # Размышление (reasoning) модели: None → дефолт конфига (enable_thinking),
    # True/False — перекрыть на запрос. Параметр генерации, НЕ часть θ.
    think: Optional[bool] = None
    # Контекстное окно (num_ctx, Ollama): None → максимум модели; иначе явное
    # значение в токенах. Вход+выход в окне (длинную статью не обрезать на входе).
    num_ctx: Optional[int] = Field(default=None, ge=512)
    publication_id: Optional[int] = None             # для записи реферата в БД


class SummarizeResponse(BaseModel):
    """Выход /summarize: реферат + диагноз от TSM (диагноз пуст для lang=en)."""
    model_config = ConfigDict(populate_by_name=True, protected_namespaces=())

    summary: str
    diag_class: Optional[DiagClass] = Field(default=None, alias="class")
    q: Optional[float] = None
    z: Optional[ZScores] = None
    model: str
    abstract_id: Optional[int] = None                # если записано в БД


# ── /iterate (итерационное реферирование, бриф §4) ───────────────────────
class IterateRequest(BaseModel):
    """Вход /iterate (бриф §6).

    Режим задаётся ЛИБО пресетом `mode` (E1–E5), ЛИБО тремя флагами вручную;
    явные флаги перекрывают пресет. Начальные θ и выбор модели — тоже вручную.
    """
    model_config = ConfigDict(protected_namespaces=())

    original_text: str = Field(min_length=1)        # d
    keywords: List[str] = Field(default_factory=list)  # K
    profile_id: Optional[str] = None                 # нужен для диагноза (lang=ru)
    # Язык реферирования: ru (диагноз/итерации) | en (однопроходно, без диагноза).
    lang: Literal["ru", "en"] = "ru"

    mode: Optional[RunMode] = None                   # пресет E1–E5 (опц.)
    # Ручная настройка (перекрывает пресет). None → берётся из пресета/дефолта.
    use_keywords: Optional[bool] = None              # с КС / без них
    use_feedback: Optional[bool] = None              # итерационный / однопроходный
    revise: Optional[bool] = None                    # передавать предыдущий реферат

    theta0: Optional[Theta] = None                   # стартовые (k,f,ι,τ,s)
    t_max: Optional[int] = Field(default=None, ge=1)  # None → из конфига (5)
    model: Optional[str] = None                      # какую загруженную модель
    backend: Optional[Backend] = None                # бэкенд (None → дефолт сервиса)
    # Размышление (reasoning): None → дефолт конфига; True/False — на запрос.
    think: Optional[bool] = None
    # Контекстное окно (num_ctx, Ollama): None → максимум модели; иначе явное.
    num_ctx: Optional[int] = Field(default=None, ge=512)
    publication_id: Optional[int] = None


class IterationRecord(BaseModel):
    """Одна итерация траектории H (бриф §4, шаг 3)."""
    model_config = ConfigDict(populate_by_name=True)

    iteration: int
    theta: Theta
    summary_text: str
    # Диагноз (z/класс/Q) пуст при lang=en (однопроходно, без TSM).
    z: Optional[ZScores] = None
    diag_class: Optional[DiagClass] = Field(default=None, alias="class")
    q: Optional[float] = None
    action: str = ""                                 # применённое действие π(c)
    seconds: float = 0.0                             # время итерации (генерация+диагноз)
    gen_seconds: float = 0.0                         # из них — генерация
    diag_seconds: float = 0.0                        # из них — вызов TSM /diagnose


class IterateResponse(BaseModel):
    """Выход /iterate: best-so-far r*, причина останова, полная траектория H."""
    best_summary: str                                # r*
    best_q: Optional[float] = None                    # Q* (пусто при lang=en)
    best_iteration: int
    total_iterations: int
    reached_target: Optional[bool] = None             # пусто при lang=en
    stop_reason: str
    trajectory: List[IterationRecord]
    # Эффективная конфигурация запуска (пресет → флаги, θ0), для воспроизводимости.
    resolved: dict
    model: str
    abstract_id: Optional[int] = None                # r* в БД (если писали)
    trajectory_file: Optional[str] = None            # путь JSON-экспорта (runs/)


# ── Сервисные эндпоинты ──────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    backend: str  # "transformers" | "ollama" | "openrouter" | "dummy"
    model: str
    dummy: bool
    tsm_url: str
    db: str  # "configured" | "unset"


class ModelInfo(BaseModel):
    id: str
    loaded: bool
    backend: str  # "transformers" | "dummy"


class ModelsResponse(BaseModel):
    default: str
    models: List[ModelInfo]


class LoadModelRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model: str
    backend: Optional[Backend] = None


class LoadModelResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str
    model: str
    backend: str


class DepsResponse(BaseModel):
    """Доступность связанных сервисов для UI (Ф8): гейтинг полей.

    tsm_ok=True → доступна итерационная генерация (реальный TSM ИЛИ dummy-TSM).
    kwe_ok=None → probe не выполнялся (KWE_URL не задан) → поле не блокируем.
    """
    tsm_url: str
    tsm_ok: bool
    tsm_mode: str                 # "live" | "dummy"
    kwe_url: Optional[str] = None
    kwe_ok: Optional[bool] = None
    backends: list[str]           # доступные для выбора в UI
    default_backend: str
    dummy: bool


class RegistriesResponse(BaseModel):
    """Реестры KGS (бриф §2): идентификаторы инструкций и форматов для UI/портала."""
    instructions: List[str]
    formats: List[str]
