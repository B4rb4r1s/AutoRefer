"""health.py — опрос /health сервисов и БД для индикаторов (бриф §7).

Простой пинг с коротким таймаутом, без кэшей и фоновых потоков: UI опрашивает
``/api/services`` раз в несколько секунд, портал каждый раз спрашивает соседей
заново (три быстрых запроса + SELECT 1). При недоступности — статус и понятная
причина, никаких падений.
"""

from __future__ import annotations

import time
from typing import Optional

import httpx
import psycopg


def probe_service(url: str, timeout_s: float, dummy: bool = False) -> dict:
    """Пинг GET {url}/health → словарь по форме schemas.ServiceStatus."""
    if dummy:
        return {"status": "dummy", "url": url,
                "detail": "клиент-заглушка портала (PORTAL_*_DUMMY)"}
    if not url:
        return {"status": "not_configured", "detail": "Адрес сервиса не задан"}
    started = time.perf_counter()
    try:
        resp = httpx.get(f"{url.rstrip('/')}/health", timeout=timeout_s)
    except httpx.HTTPError as exc:
        return {"status": "unavailable", "url": url, "detail": str(exc)}
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    if resp.status_code != 200:
        return {"status": "error", "url": url, "latency_ms": latency_ms,
                "detail": f"/health → {resp.status_code}"}
    return {"status": "ok", "url": url, "latency_ms": latency_ms}


def probe_db(dsn: Optional[str], timeout_s: float) -> dict:
    """Проверка общей БД: not_configured без DSN, иначе SELECT 1."""
    if not dsn:
        return {"status": "not_configured",
                "detail": "DB_DSN не задан (строгий режим, решение Gate)"}
    started = time.perf_counter()
    try:
        with psycopg.connect(dsn, connect_timeout=max(int(timeout_s), 1)) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error as exc:
        return {"status": "unavailable", "detail": str(exc).strip()}
    return {"status": "ok",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1)}


def check_services(settings) -> dict:
    """Все индикаторы разом (форма schemas.ServicesResponse)."""
    t = settings.health_timeout_s
    return {
        "kwe": probe_service(settings.kwe_url, t, settings.kwe_dummy),
        "kgs": probe_service(settings.kgs_url, t, settings.kgs_dummy),
        "tsm": probe_service(settings.tsm_url, t, settings.tsm_dummy),
        "db": probe_db(settings.db_dsn, t),
    }
