"""config.py — настройки портала (бриф §10): адреса сервисов, БД, таймауты.

Все настройки читаются из окружения. Portal-специфичные ключи — с префиксом
``PORTAL_``; адреса сервисов и DSN совместимы с корневым ``.env.example``:
``KWE_URL``, ``KGS_URL``, ``TSM_URL``, ``DB_DSN``.

БД — СТРОГО по ``DB_DSN`` (решение Gate Ф0): авторежим data/db.py
(remote-first) порталом не используется. Нет DSN → операции с БД недоступны,
индикатор в /api/services показывает not_configured.

Канонические порты сервисов: KWE 8008, KGS 8010, TSM 8020 (дашборд TSM 8050 —
не API). Значения по умолчанию — localhost для WSL-разработки; в docker-compose
адреса задаются переменными окружения (kwe:8008 и т.д.).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PORTAL_",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Адреса сервисов ─────────────────────────────────────────────────
    kwe_url: str = Field(
        default="http://localhost:8008",
        validation_alias=AliasChoices("KWE_URL", "PORTAL_KWE_URL"),
    )
    kgs_url: str = Field(
        default="http://localhost:8010",
        validation_alias=AliasChoices("KGS_URL", "PORTAL_KGS_URL"),
    )
    tsm_url: str = Field(
        default="http://localhost:8020",
        validation_alias=AliasChoices("TSM_URL", "PORTAL_TSM_URL"),
    )

    # ── БД (строго DB_DSN, без remote-first; решение Gate) ──────────────
    db_dsn: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DB_DSN", "PORTAL_DB_DSN"),
    )

    # ── Таймауты HTTP, сек ───────────────────────────────────────────────
    # Health-пинг короткий; рабочие вызовы долгие: KWE инициализирует Stanza
    # при первом запросе, KGS крутит итерационный цикл с генерацией, TSM
    # считает BERTScore по корпусу при калибровке.
    health_timeout_s: float = 2.0
    kwe_timeout_s: float = 600.0
    kgs_timeout_s: float = 3600.0
    tsm_timeout_s: float = 7200.0

    # ── Заглушки клиентов (бриф §12 KGS: проверка UX без сервисов) ───────
    # PORTAL_KWE_DUMMY=true и т.п. Не путать с KGS_DUMMY/KWE_DUMMY — те
    # включают заглушки ВНУТРИ самих сервисов.
    kwe_dummy: bool = False
    kgs_dummy: bool = False
    tsm_dummy: bool = False

    # ── Сервис ───────────────────────────────────────────────────────────
    port: int = 8080
    results_dir: Path = _PORTAL_ROOT / "results"   # CSV-выгрузки (§8)
    default_source: str = "480"                    # целевой корпус (§8)

    # ── Загрузка документов в корпус (фича ingest) ──────────────────────
    # Стейджинг разобранных PDF между предпросмотром и подтверждением.
    ingest_dir: Path = _PORTAL_ROOT / "ingest_staging"
    # Режим «путь к каталогу на сервере»: разрешённый корень (безопасность —
    # сканировать только внутри него). None → режим каталога отключён.
    ingest_allowed_root: Optional[str] = None
    ingest_max_files: int = 1000
    ingest_max_file_mb: int = 50


settings = Settings()
