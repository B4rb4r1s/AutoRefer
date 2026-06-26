"""Конфигурация портала через переменные окружения."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    kwe_url: str = os.getenv("KWE_URL", "http://kwe:8000")
    kgs_url: str = os.getenv("KGS_URL", "http://kgs:8010")

    # Внешний адрес автономного KWE-GUI (iframe на странице /kwe), по аналогии с TSM.
    # Пусто → iframe не показывается, остаётся форма прямого вызова KWE /extract.
    kwe_gui_url: str = os.getenv("KWE_GUI_URL", "")

    # TSM_URL — внешний адрес для iframe, открывается браузером пользователя
    # (по умолчанию localhost:8050).
    # TSM_URL_INTERNAL — внутренний адрес для health-check из контейнера портала
    # (по умолчанию по имени docker-сервиса).
    tsm_url: str = os.getenv("TSM_URL", "http://localhost:8050")
    tsm_url_internal: str = os.getenv("TSM_URL_INTERNAL", "http://tsm:8050")

    db_dsn: str = os.getenv(
        "DB_DSN",
        "postgresql://user:1234@db:5432/articles",
    )

    # При DUMMY=true KGS-клиент возвращает заглушку
    # (для локальной отладки без удалённого LLM-сервера)
    kgs_dummy: bool = _env_bool("KGS_DUMMY", False)
    kwe_dummy: bool = _env_bool("KWE_DUMMY", False)

    # Устройство для BERTScore при локальном вычислении
    bertscore_device: str = os.getenv("BERTSCORE_DEVICE", "cpu")

    # Таймауты HTTP-вызовов, сек.
    # KGS_TIMEOUT=0 (или отрицательное) → без таймаута (рекомендуется для
    # тяжёлых LLM-моделей с длинными max_new_tokens / max_seq_len).
    kwe_timeout: float = float(os.getenv("KWE_TIMEOUT", "600"))
    kgs_timeout: float = float(os.getenv("KGS_TIMEOUT", "0"))

    portal_version: str = "0.1.0"


settings = Settings()
