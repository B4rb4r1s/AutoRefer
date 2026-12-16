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

from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from .selection import Strategy
from .registries import FORMAT_IDS, INSTRUCTION_IDS

# Семь диагностических классов (владелец — TSM, бриф §1).
DiagClass = Literal["c1", "c2", "c3", "c4", "c5", "c6", "c7"]
# Пресеты режимов генерации (бриф §5).
RunMode = Literal["E1", "E2", "E3", "E4", "E5"]
# Бэкенды генерации (Ф1/Ф1.5); выбираются на запрос. `openrouter` — облачный
# OpenAI-совместимый API (перечень должен совпадать с `generator._BACKENDS`).
Backend = Literal["transformers", "ollama", "openrouter", "dummy"]
Aspect = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
_ASPECT_DESCRIPTION = (
    "Предметная область, на которой фокусируется реферат. Если поле не задано, "
    "генерируется обычный реферат. TSM оценивает реферат относительно полной статьи"
)
PromptText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class RunPrompts(BaseModel):
    """Промпты на весь прогон, включая ревизию."""

    system: Optional[PromptText] = Field(
        default=None, description="Системная инструкция вместо штатной на каждой итерации")
    user: Optional[PromptText] = Field(
        default=None, description="Требования, добавляемые к пользовательскому сообщению. "
                                  "Поддерживается плейсхолдер `{target_words}`")


class ErrorResponse(BaseModel):
    """Тело любой ошибки сервиса: FastAPI отдаёт единственное поле `detail`."""
    detail: str | dict = Field(
        description="Человекочитаемая причина отказа (русский язык)",
        examples=["Генератор: модель вернула пустой ответ"])


# ── Диагностика (зеркало ответа TSM /diagnose) ───────────────────────────
class ZScores(BaseModel):
    """z-отклонения относительно калибровочного профиля (из TSM)."""
    lex: float = Field(description="Лексическая ось (ROUGE-L): > 0 — избыточное "
                                   "копирование оригинала, < 0 — утрата терминологии")
    sem: float = Field(description="Семантическая ось (BERTScore): < 0 — смысл "
                                   "передан не полностью, > 0 — семантический выброс")
    comp: float = Field(description="Ось сжатия: > 0 — реферат длиннее нормы, "
                                    "< 0 — короче")


class RawMetrics(BaseModel):
    """Сырые базовые метрики (из TSM, для прозрачности траектории)."""
    lex: float = Field(description="ROUGE-L (precision) реферата относительно оригинала")
    sem: float = Field(description="BERTScore F1 реферата относительно оригинала")
    comp: float = Field(description="Коэффициент сжатия: длина реферата / длина "
                                    "оригинала (единица — из профиля, по умолчанию символы)")


# ── Вектор управляющих параметров θ (бриф §2) ────────────────────────────
class Theta(BaseModel):
    """θ = (k, f, ι, τ, s). Границы Θ проверяются здесь; политика их держит
    через clamping (policy.clamp_theta)."""

    instruction: str = Field(
        default="INSTR_NEUTRAL",
        description="ι — инструкция (стиль реферата): ключ реестра `GET /registries`")
    fmt: str = Field(
        default="FMT_LIST",
        description="f — формат подачи ключевых терминов: ключ реестра `GET /registries`")
    k: int = Field(default=15, ge=5, le=30,
                   description="Сколько первых (самых весомых) терминов подать модели")
    temperature: float = Field(default=0.3, ge=0.1, le=0.9,
                               description="τ — температура генерации")
    target_words: Optional[int] = Field(
        default=None, ge=50,
        description="s — целевая длина реферата в словах. Пусто — длина по "
                    "умолчанию для инструкции (150; сжатая — 100, детализирующая — 200)")
    # Пользовательские переопределения сохраняются при коррекции.
    instruction_text: Optional[str] = Field(
        default=None,
        description="Свой текст системной инструкции вместо ключа `instruction` "
                    "(на весь прогон)")
    format_template: Optional[str] = Field(
        default=None,
        description="Свой шаблон блока терминов с плейсхолдером `{keywords}` "
                    "вместо формата `fmt` (на весь прогон)")
    user_template: Optional[str] = Field(
        default=None,
        description="Свой текст пользовательского сообщения вместо штатной шапки "
                    "запроса; подставляются `{target_words}` и `{document}` (если "
                    "`{document}` не упомянут, текст статьи дописывается в конец). "
                    "В режиме ревизии (E5) не действует")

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

    max_generation_requests: Optional[int] = Field(default=None, ge=0)
    seed: Optional[int] = None
    repeat: int = Field(default=0, ge=0)
    selection_strategy: Strategy = Field(default="R0", description="R0 — максимум Q, R1 — максимум Q среди c1, при отсутствии c1 — R0")
    original_text: str = Field(min_length=1, description="d — текст статьи")
    aspect: Optional[Aspect] = Field(default=None, description=_ASPECT_DESCRIPTION)
    prompts: Optional[RunPrompts] = Field(default=None, description="Промпты на весь прогон")
    keywords: List[str] = Field(
        default_factory=list,
        description="K — ключевые термины по убыванию веса. Пустой список — "
                    "генерация без терминов. KGS термины не извлекает")
    expected_encoder: Optional[str] = None
    expected_revision: Optional[str] = None
    profile_id: Optional[str] = Field(
        default=None,
        description="Калибровочный профиль TSM. Обязателен при `lang=ru`, при "
                    "`lang=en` не используется")
    lang: Literal["ru", "en"] = Field(
        default="ru",
        description="Язык реферата: `ru` — с диагнозом TSM; `en` — без диагноза "
                    "и без терминов")
    theta: Optional[Theta] = Field(
        default=None, description="Параметры генерации θ. Пусто — θ₀ из конфигурации")
    model: Optional[str] = Field(
        default=None,
        description="Модель генерации (`GET /models`). Пусто — модель по "
                    "умолчанию выбранного бэкенда")
    backend: Optional[Backend] = Field(
        default=None, description="Бэкенд генерации. Пусто — бэкенд по умолчанию сервиса")
    think: Optional[bool] = Field(
        default=None,
        description="Режим размышления reasoning-моделей. Пусто — как в "
                    "конфигурации сервиса. Параметр генерации, не часть θ")
    num_ctx: Optional[int] = Field(
        default=None, ge=512,
        description="Контекстное окно Ollama в токенах (вход и выход вместе). "
                    "Пусто — максимум модели")
    publication_id: Optional[int] = Field(
        default=None,
        description="Публикация в БД. Если задана, реферат сохраняется в "
                    "`abstracts`, а TSM записывает его метрики")


class SummarizeResponse(BaseModel):
    """Выход /summarize: реферат + диагноз от TSM (диагноз пуст для lang=en)."""
    model_config = ConfigDict(populate_by_name=True, protected_namespaces=())

    profile_id: Optional[str] = None
    encoder: Optional[str] = None
    profile_revision: Optional[str] = None
    metrics: Optional[RawMetrics] = None
    accounting: dict = Field(default_factory=dict, description="generation_requests и service_requests — счётчики, attempts и services — журналы")
    resolved: dict = Field(default_factory=dict)
    summary: str = Field(description="Текст реферата")
    diag_class: Optional[DiagClass] = Field(
        default=None, alias="class",
        description="Диагностический класс c1…c7 (пусто при `lang=en`)")
    q: Optional[float] = Field(default=None,
                               description="Метрика качества Q (пусто при `lang=en`)")
    z: Optional[ZScores] = Field(default=None,
                                 description="z-отклонения по осям (пусто при `lang=en`)")
    model: str = Field(description="Модель, которая сгенерировала реферат")
    abstract_id: Optional[int] = Field(
        default=None, description="Номер реферата в БД, если он был записан")


# ── /iterate (итерационное реферирование, бриф §4) ───────────────────────
class IterateRequest(BaseModel):
    """Вход /iterate (бриф §6).

    Режим задаётся ЛИБО пресетом `mode` (E1–E5), ЛИБО тремя флагами вручную;
    явные флаги перекрывают пресет. Начальные θ и выбор модели — тоже вручную.
    """
    model_config = ConfigDict(protected_namespaces=())

    max_generation_requests: Optional[int] = Field(default=None, ge=0)
    seed: Optional[int] = None
    repeat: int = Field(default=0, ge=0)
    selection_strategy: Strategy = Field(default="R0", description="R0 — максимум Q, R1 — максимум Q среди c1, при отсутствии c1 — R0")
    original_text: str = Field(min_length=1, description="d — текст статьи")
    aspect: Optional[Aspect] = Field(default=None, description=_ASPECT_DESCRIPTION)
    prompts: Optional[RunPrompts] = Field(default=None, description="Промпты на весь прогон")
    keywords: List[str] = Field(
        default_factory=list,
        description="K — ключевые термины по убыванию веса. KGS термины не извлекает")
    expected_encoder: Optional[str] = None
    expected_revision: Optional[str] = None
    profile_id: Optional[str] = Field(
        default=None,
        description="Калибровочный профиль TSM. Обязателен при `lang=ru`")
    lang: Literal["ru", "en"] = Field(
        default="ru",
        description="Язык реферата: `ru` — цикл с диагнозом; `en` — один проход "
                    "без диагноза и без терминов")

    mode: Optional[RunMode] = Field(
        default=None,
        description="Пресет режима E1–E5 — задаёт три флага ниже. Флаг, "
                    "переданный явно, перекрывает пресет")
    use_keywords: Optional[bool] = Field(
        default=None, description="Подавать ли модели ключевые термины")
    use_feedback: Optional[bool] = Field(
        default=None,
        description="Итерационный режим с коррекцией по диагнозу; `false` — один проход")
    revise: Optional[bool] = Field(
        default=None,
        description="Ревизия: на шаге коррекции модель правит свой предыдущий "
                    "реферат, а не пишет заново (только в итерационном режиме)")

    theta0: Optional[Theta] = Field(
        default=None,
        description="Стартовые параметры θ₀. Пусто — значения по умолчанию сервиса")
    t_max: Optional[int] = Field(
        default=None, ge=1,
        description="Бюджет итераций. Пусто — из конфигурации (`KGS_T_MAX`, по умолчанию 5)")
    model: Optional[str] = Field(
        default=None,
        description="Модель генерации (`GET /models`). Пусто — модель по "
                    "умолчанию выбранного бэкенда")
    backend: Optional[Backend] = Field(
        default=None, description="Бэкенд генерации. Пусто — бэкенд по умолчанию сервиса")
    think: Optional[bool] = Field(
        default=None,
        description="Режим размышления reasoning-моделей. Пусто — как в "
                    "конфигурации сервиса")
    num_ctx: Optional[int] = Field(
        default=None, ge=512,
        description="Контекстное окно Ollama в токенах (вход и выход вместе). "
                    "Пусто — максимум модели")
    publication_id: Optional[int] = Field(
        default=None,
        description="Публикация в БД. Если задана, выбранный реферат сохраняется в "
                    "`abstracts`, а TSM записывает его метрики")


class IterationRecord(BaseModel):
    """Одна итерация траектории H (бриф §4, шаг 3)."""
    model_config = ConfigDict(populate_by_name=True)

    profile_id: Optional[str] = None
    encoder: Optional[str] = None
    profile_revision: Optional[str] = None
    metrics: Optional[RawMetrics] = None
    iteration: int = Field(description="Номер итерации, с 0")
    theta: Theta = Field(description="Параметры θ, с которыми сгенерирован этот вариант")
    summary_text: str = Field(description="Текст реферата этой итерации")
    z: Optional[ZScores] = Field(default=None,
                                 description="z-отклонения (пусто при `lang=en`)")
    diag_class: Optional[DiagClass] = Field(
        default=None, alias="class", description="Диагноз c1…c7 (пусто при `lang=en`)")
    q: Optional[float] = Field(default=None, description="Метрика Q (пусто при `lang=en`)")
    theta_changed: Optional[bool] = None
    request_changed: Optional[bool] = None
    action: str = Field(
        default="",
        description="Что политика изменила в θ после диагноза; пусто, если на "
                    "этой итерации цикл остановился")
    seconds: float = Field(default=0.0,
                           description="Длительность итерации, с: генерация и диагноз")
    gen_seconds: float = Field(default=0.0, description="Из них — генерация, с")
    diag_seconds: float = Field(default=0.0,
                                description="Из них — вызов TSM `/diagnose`, с")


class IterateResponse(BaseModel):
    """Выход /iterate. Поля best_* содержат рекорд Q, selected_* — выдачу."""
    policy_version: str = "legacy"
    selection_strategy: Strategy = Field(default="R0", description="R0 — максимум Q, R1 — максимум Q среди c1, при отсутствии c1 — R0")
    selected_iteration: Optional[int] = None
    selected_summary: Optional[str] = None
    selected_q: Optional[float] = None
    selected_class: Optional[DiagClass] = None
    last_class: Optional[DiagClass] = None
    ever_reached_target: Optional[bool] = None
    accounting: dict = Field(default_factory=dict, description="generation_requests и service_requests — счётчики, attempts и services — журналы")
    best_summary: str = Field(description="r* — лучший реферат траектории (по максимуму Q)")
    best_q: Optional[float] = Field(default=None,
                                    description="Q* — его метрика (пусто при `lang=en`)")
    best_iteration: int = Field(description="Номер итерации лучшего реферата")
    total_iterations: int = Field(description="Сколько итераций выполнено")
    reached_target: Optional[bool] = Field(
        default=None,
        description="Попала ли последняя итерация в целевую зону c1 (пусто при `lang=en`)")
    stop_reason: str = Field(
        description="Причина останова: `reached_target`, `q_early_stop`, "
                    "`t_max_reached`, `stagnation`, `stuck_theta`, `unchanged_request`, `single_pass`, `request_budget`, `generation_failed`")
    trajectory: List[IterationRecord] = Field(description="Траектория H — все итерации")
    resolved: dict = Field(
        description="Фактически применённая конфигурация: флаги после разбора "
                    "пресета, θ₀, язык и аспект (если задан) — для воспроизводимости")
    model: str = Field(description="Модель, которая генерировала")
    abstract_id: Optional[int] = Field(
        default=None, description="Номер выбранного реферата в БД, если он был записан")
    trajectory_file: Optional[str] = Field(
        default=None, description="Путь к JSON-файлу траектории на сервере (`runs/`)")


# ── Сервисные эндпоинты ──────────────────────────────────────────────────
class HealthResponse(BaseModel):
    """Состояние сервиса и его конфигурация генерации."""
    status: str = Field(description="`ok`, если процесс жив")
    backend: str = Field(description="Бэкенд по умолчанию: `transformers`, "
                                     "`ollama`, `openrouter` или `dummy`")
    model: str = Field(description="Модель по умолчанию")
    dummy: bool = Field(description="Включена заглушка генератора (`KGS_DUMMY`)")
    tsm_url: str = Field(description="Адрес TSM, к которому обращается цикл")
    db: str = Field(description="`configured` — задан `DB_DSN` и рефераты "
                                "сохраняются; `unset` — не сохраняются")


class ModelInfo(BaseModel):
    """Модель в перечне бэкенда."""
    id: str = Field(description="Идентификатор для поля `model` (тег Ollama, "
                                "репозиторий Hugging Face, id облачной модели)")
    loaded: bool = Field(description="Модель уже загружена в память")
    backend: str = Field(description="Бэкенд, которому принадлежит модель")


class ModelsResponse(BaseModel):
    """Перечень моделей бэкенда."""
    default: str = Field(description="Модель по умолчанию для этого бэкенда")
    models: List[ModelInfo] = Field(description="Доступные модели")


class LoadModelRequest(BaseModel):
    """Запрос на предзагрузку модели."""
    model_config = ConfigDict(protected_namespaces=())
    model: str = Field(description="Идентификатор модели; для `ollama` — тег, "
                                   "веса будут скачаны при отсутствии")
    backend: Optional[Backend] = Field(
        default=None, description="Бэкенд. Пусто — бэкенд по умолчанию сервиса")


class LoadModelResponse(BaseModel):
    """Результат предзагрузки модели."""
    model_config = ConfigDict(protected_namespaces=())
    status: str = Field(description="`ok` — модель готова к генерации")
    model: str = Field(description="Идентификатор загруженной модели")
    backend: str = Field(description="Бэкенд, в который она загружена")


class DepsResponse(BaseModel):
    """Доступность связанных сервисов для UI (Ф8): гейтинг полей.

    tsm_ok=True → доступна итерационная генерация (реальный TSM ИЛИ dummy-TSM).
    kwe_ok=None → probe не выполнялся (KWE_URL не задан) → поле не блокируем.
    """
    tsm_url: str = Field(description="Адрес TSM")
    tsm_ok: bool = Field(description="TSM отвечает (или включена его заглушка): "
                                     "доступен режим с диагнозом")
    tsm_mode: str = Field(description="`live` — настоящий TSM, `dummy` — заглушка")
    kwe_url: Optional[str] = Field(default=None,
                                   description="Адрес KWE, если задан `KWE_URL`")
    kwe_ok: Optional[bool] = Field(
        default=None, description="KWE отвечает; пусто — KWE не опрашивался")
    backends: list[str] = Field(description="Бэкенды, доступные для выбора")
    default_backend: str = Field(description="Бэкенд по умолчанию")
    dummy: bool = Field(description="Включена заглушка генератора (`KGS_DUMMY`)")


class RegistriesResponse(BaseModel):
    """Реестры KGS (бриф §2): идентификаторы инструкций и форматов для UI/портала."""
    instructions: List[str] = Field(description="Допустимые значения `theta.instruction`")
    formats: List[str] = Field(description="Допустимые значения `theta.fmt`")
