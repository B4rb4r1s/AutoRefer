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

from .calibration import run_calibration
from .clients import build_kgs_client, build_kwe_client, build_tsm_client
from .config import settings
from .db import PortalDB
from .experiments import run_experiment
from .orchestrator import execute_run
from .results import experiments_dir
from .schemas import RunRequest
from .study import run_study

logger = logging.getLogger("portal.tasks")

_kwe_client = build_kwe_client(settings)
_kgs_client = build_kgs_client(settings)
_tsm_client = build_tsm_client(settings)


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
    except Exception:                                  # noqa: BLE001
        logger.exception("Прогон %d: задача упала", run_id)
    finally:
        db.close()


def run_experiment_task(experiment_id: int, config_dict: dict,
                        pub_ids: list[int]) -> None:
    """Фоновая задача эксперимента: пакетный прогон над выборкой."""
    try:
        db = PortalDB(settings.db_dsn)
    except RuntimeError:
        logger.error("Эксперимент %d: DB_DSN не задан, задача не исполнена",
                     experiment_id)
        return
    try:
        run_experiment(db, _kwe_client, _kgs_client, experiment_id,
                       config_dict, pub_ids, experiments_dir(settings.results_dir))
    except Exception:                                  # noqa: BLE001
        logger.exception("Эксперимент %d: задача упала", experiment_id)
    finally:
        db.close()


def run_calibration_task(calibration_id: int, params: dict) -> None:
    """Фоновая задача калибровки: долгий синхронный вызов TSM /calibrate."""
    try:
        db = PortalDB(settings.db_dsn)
    except RuntimeError:
        logger.error("Калибровка %d: DB_DSN не задан, задача не исполнена",
                     calibration_id)
        return
    try:
        run_calibration(db, _tsm_client, calibration_id, params)
    except Exception:                                  # noqa: BLE001
        logger.exception("Калибровка %d: задача упала", calibration_id)
    finally:
        db.close()


def run_study_task(study_id: int, base_dict: dict, factors: dict,
                   pub_ids: list[int]) -> None:
    """Фоновая задача факторного перебора (§9): сетка конфигураций × выборка."""
    try:
        db = PortalDB(settings.db_dsn)
    except RuntimeError:
        logger.error("Исследование %d: DB_DSN не задан, задача не исполнена",
                     study_id)
        return
    try:
        run_study(db, _kwe_client, _kgs_client, study_id,
                  base_dict, factors, pub_ids, settings.results_dir)
    except Exception:                                  # noqa: BLE001
        logger.exception("Исследование %d: задача упала", study_id)
    finally:
        db.close()
