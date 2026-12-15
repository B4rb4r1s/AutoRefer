"""config.py — значения по умолчанию KGS (бриф §2, §3, §9).

Все настройки читаются из окружения. KGS-специфичные ключи — с префиксом
``KGS_`` (напр. ``KGS_MODEL_NAME``); два общих ключа совместимы с корневым
``.env.example``: ``TSM_URL`` и ``DB_DSN``.

Канон (бриф §1, §2): единый цикл на все режимы, best-so-far, T_max=5,
устройство (GPU) конфигурируемо, веса bfloat16. Никакой математики метрики —
она в TSM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KGS_",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),  # разрешаем поля с префиксом model_
    )

    # ── Модель и устройство (бриф §3) ───────────────────────────────────
    model_name: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct",
        validation_alias=AliasChoices("KGS_MODEL_NAME", "KGS_MODEL"),
    )
    device: str = "cuda"        # конфигурируемо; для CPU/демо — cpu
    torch_dtype: str = "bfloat16"
    max_seq_len: int = 32768
    # Кэш весов Transformers — в папке проекта (аналог ./ollama_models), чтобы
    # веса персистились на хосте через bind-mount ./:/app и не тянулись заново.
    hf_cache_dir: str = str(_KGS_ROOT / "transformers_models")
    enable_thinking: bool = False

    # ── Бэкенд генерации (Ф1.5) ─────────────────────────────────────────
    # "transformers" — локальные веса в образе; "ollama" — генерация в отдельном
    # сервисе (KGS-образ лёгкий); "dummy" — заглушка (или флаг KGS_DUMMY).
    # ВАЖНО: бэкенд и квантование влияют на числа Q — фиксируются в траектории.
    backend: str = "transformers"

    # ── Ollama (Ф1.5) ───────────────────────────────────────────────────
    ollama_url: str = Field(
        default="http://ollama:11434",
        validation_alias=AliasChoices("OLLAMA_URL", "KGS_OLLAMA_URL"),
    )
    ollama_model: str = "qwen2.5:7b-instruct"  # тег Ollama (не HF-repo id)
    ollama_keep_alive: str = "5m"
    ollama_timeout_s: float = 300.0
    ollama_pull_timeout_s: float = 1800.0      # скачивание весов через /load_model
    ollama_seed: Optional[int] = None          # для детерминизма (опц.)
    # Контекстное окно num_ctx. КРИТИЧНО для длинных статей: Ollama по умолчанию
    # берёт лишь ~2048–4096 токенов НЕЗАВИСИМО от модели и МОЛЧА обрезает вход —
    # реферат строится по огрызку. Поэтому окно задаём явно. В запросе num_ctx:
    # None → максимум модели (резолвится через /api/show, кэшируется); иначе
    # явное значение (4096/8192/…). Всё вход+выход считается в окне.
    ollama_num_ctx_fallback: int = 8192        # если /api/show без context_length
    ollama_num_ctx_cap: Optional[int] = None   # верхний предел даже для «максимума» (VRAM)
    ollama_show_timeout_s: float = 10.0        # таймаут /api/show (резолв максимума)

    # ── Облачный OpenAI-совместимый бэкенд (OpenRouter и др.) ────────────
    # backend="openrouter" — генерация во внешнем API по схеме OpenAI
    # (POST /chat/completions). Сменой openrouter_url работает с OpenRouter /
    # OpenAI / Together / локальным vLLM. Ключ — СТРОГО из окружения, в код и
    # образ не вшивается. ВАЖНО (Глава 4): облачные модели недетерминированы и
    # версионируются на стороне провайдера — provider+model+дата фиксируются в
    # провенансе прогона (как бэкенд/квантование у локальных, бриф §12.3).
    openrouter_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=AliasChoices("OPENROUTER_URL", "KGS_OPENROUTER_URL"),
    )
    openrouter_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "KGS_OPENROUTER_API_KEY"),
    )
    openrouter_model: str = Field(
        default="deepseek/deepseek-chat-v3-0324:free",
        validation_alias=AliasChoices("OPENROUTER_MODEL", "KGS_OPENROUTER_MODEL"),
    )
    # Курируемый список моделей для выбора в UI: CSV в env перекрывает дефолт
    # (DEFAULT_OPENROUTER_MODELS). Задавайте модели, доступные под вашим ключом.
    openrouter_models: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("KGS_OPENROUTER_MODELS",),
    )
    openrouter_timeout_s: float = 120.0
    # Необязательные заголовки атрибуции OpenRouter.
    openrouter_referer: Optional[str] = None
    openrouter_title: Optional[str] = "AutoRefer"

    # ── Режимы заглушек (тесты/демо без GPU и без поднятого TSM) ─────────
    # dummy=True → API использует DummyGenerator вместо Transformers (Ф1).
    dummy: bool = Field(
        default=False,
        validation_alias=AliasChoices("KGS_DUMMY", "KGS_DUMMY_GENERATOR"),
    )
    # tsm_dummy=True → вместо HTTP-клиента TSM используется DummyTSMClient.
    tsm_dummy: bool = False

    # ── Связи с сервисами (бриф §6) ─────────────────────────────────────
    # Единственный источник метрики — TSM /diagnose. Термины K передаёт portal.
    tsm_url: str = Field(
        default="http://tsm:8020",
        validation_alias=AliasChoices("TSM_URL", "KGS_TSM_URL"),
    )
    tsm_timeout_s: float = Field(default=120.0, gt=0)

    # KWE — KGS его функционально НЕ зовёт (термины K даёт portal). Адрес нужен
    # только для UI-проверки доступности (/deps); probe включается, если задан.
    kwe_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("KWE_URL", "KGS_KWE_URL"),
    )
    deps_timeout_s: float = 2.0   # таймаут health-probe связанных сервисов

    # ── Хранилище (бриф §7) ─────────────────────────────────────────────
    # Строго этот DSN (без remote-first логики data/db.py). None → запись
    # рефератов отключена, траектория пишется только в файл (runs/).
    db_dsn: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DB_DSN", "KGS_DB_DSN"),
    )
    runs_dir: Path = _KGS_ROOT / "runs"   # JSON-экспорт траекторий (бриф §7)

    port: int = 8010

    # ── Бюджет цикла и условия останова (бриф §4) ───────────────────────
    t_max: int = Field(default=5, ge=1)
    max_generation_requests: Optional[int] = Field(default=None, ge=0)
    stagnation_window: int = Field(default=3, ge=1)
    stagnation_eps: float = Field(default=0.01, ge=0)
    # Порог раннего останова по Q (бриф §4, условие ii). В идеале берётся из
    # калибровочного профиля TSM (напр. 90-й перцентиль Q) и передаётся порталом;
    # None → условие раннего останова по Q отключено (полагаемся на c1/T_max/…).
    q_early_stop: Optional[float] = Field(default=None, ge=0, le=1)

    # ── Область Θ вектора θ=(k,f,ι,τ,s) (бриф §2) ───────────────────────
    k_min: int = 5
    k_max: int = 30
    k0: int = 15
    tau_min: float = 0.1
    tau_max: float = 0.9
    tau0: float = 0.3
    s0: int = 150                       # стартовая целевая длина, слов
    target_words_floor: int = 50        # безусловный нижний пол
    target_words_min_factor: float = 0.5
    target_words_max_factor: float = 2.0
    instruction0: str = "INSTR_NEUTRAL"
    fmt0: str = "FMT_LIST"

    # ── Параметры декодирования (перенос из .old, финализируются на Ф1) ──
    max_new_tokens: int = 800
    min_new_tokens: int = 30
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_beams: int = 1
    # Связь θ.target_words → лимиты токенов (реальный контроль длины, Ф1).
    enforce_length: bool = True
    length_buffer_words: int = 100
    tokens_per_word: float = 2.0

    # ── Загрузка модели (Ф1) ────────────────────────────────────────────
    # Версия весов фиксируется для воспроизводимости (бриф §3). None → main.
    revision: Optional[str] = None
    trust_remote_code: bool = True
    hf_token: Optional[str] = None

    # ── Обработка отказов генерации (бриф §3) ───────────────────────────
    # Пустой ответ / слишком короткий / не на целевом языке / исключение →
    # повторная попытка БЕЗ расхода итерации. Это
    # техническая обработка, а не диагностический класс.
    gen_max_retries: int = Field(default=2, ge=0)
    gen_min_chars: int = 20
    gen_lang: str = "ru"
    gen_lang_min_ratio: float = 0.3    # мин. доля кириллицы для gen_lang="ru"
    generation_timeout_s: Optional[float] = None  # → generate(max_time=...)

    # Обрыв по длине (done_reason=length) с ПУСТЫМ content: бюджета токенов не
    # хватило до ответа — типично для reasoning-моделей (gpt-oss и т.п.), где
    # анализ съедает num_predict. Тогда генератор повышает лимит и повторяет
    # (в отличие от обычного повтора с тем же бюджетом — тот бесполезен). Кап —
    # верхний предел num_predict/max_tokens при эскалации.
    gen_length_escalate_factor: float = 2.0
    gen_length_escalate_tries: int = Field(default=3, ge=0)
    gen_length_escalate_cap: int = 4096

    @model_validator(mode="after")
    def validate_bounds(self):
        if not (5 <= self.k_min <= self.k0 <= self.k_max <= 30
                and .1 <= self.tau_min <= self.tau0 <= self.tau_max <= .9
                and 50 <= self.target_words_floor <= self.s0
                and 0 < self.target_words_min_factor <= 1 <= self.target_words_max_factor):
            raise ValueError("Границы Θ несовместимы со стартовыми параметрами")
        return self

    def decoding_params(self, temperature: float) -> dict:
        """Базовый набор параметров декодирования; τ управляется циклом (θ)."""
        return {
            "temperature": temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": self.min_new_tokens,
        }


settings = Settings()
