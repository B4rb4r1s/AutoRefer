"""tasks.py — фоновое исполнение прогонов (бриф §3).

Фоновые задачи FastAPI (BackgroundTasks, без брокеров и очередей); статус и
прогресс — ТОЛЬКО в БД (portal_runs), чтобы результаты переживали перезапуск
портала: повисшие задачи на старте помечаются interrupted (см. api.lifespan).

Каждая задача открывает СВОЁ соединение с БД: BackgroundTasks исполняет
sync-функции в тредпуле, а соединение psycopg не разделяется между потоками.
Клиенты сервисов — свои экземпляры (httpx.Client потокобезопасен, но модульные
экземпляры api.py не тащим, чтобы не плодить циклический импорт).
"""

from __future__ import annotations

import logging

from .clients import build_kgs_client, build_kwe_client
from .config import settings
from .db import PortalDB
from .orchestrator import execute_run
from .schemas import RunRequest

logger = logging.getLogger("portal.tasks")

_kwe_client = build_kwe_client(settings)
_kgs_client = build_kgs_client(settings)


def run_single_task(run_id: int, request: RunRequest) -> None:
    """Фоновая задача одиночного прогона: своё соединение, статусы в БД."""
    try:
        db = PortalDB(settings.db_dsn)
    except RuntimeError:
        # DSN пропал между принятием задачи и стартом — некуда писать статус.
        logger.error("Прогон %d: DB_DSN не задан, задача не исполнена", run_id)
        return
    try:
        execute_run(db, _kwe_client, _kgs_client, run_id, request)
    finally:
        db.close()
