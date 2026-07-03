"""api.py — FastAPI портала: оркестрация, история, справочники, индикаторы.

Статус Ф4 (калибровка): ``POST /api/calibrations`` живой — запуск калибровки
профиля через TSM ``/calibrate`` в фоне (статус в БД, готовый профиль в
``/api/profiles``); плюс пакетные эксперименты Ф3, сквозной прогон Ф1,
индикаторы, публикации, история, справочники-прокси. Portal не считает
метрики и не калибрует сам — только оркеструет.

Соглашения об ошибках: недоступный сосед → 502 (UpstreamError), проблемы
БД → 503 (psycopg.Error или отсутствие DB_DSN).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Optional

import psycopg
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .clients import (UpstreamError, build_kgs_client, build_kwe_client,
                      build_tsm_client)
from .config import settings
from .db import PortalDB, run_row_to_info
from .health import check_services
from .experiments import (inner_config, resolve_selection,
                          wrap_experiment_config)
from .results import experiment_csv
from .schemas import (CalibrationRequest, ExperimentDetail, ExperimentRequest,
                      HealthResponse, LoadModelRequest, PublicationList,
                      RunAccepted, RunInfo, RunList, RunRequest,
                      ServicesResponse)
from .tasks import (run_calibration_task, run_experiment_task,
                    run_single_task)

logger = logging.getLogger("portal")

VERSION = "0.5.0-phase4"

_WEB_DIR = Path(__file__).resolve().parents[1] / "web"

kwe_client = build_kwe_client(settings)
kgs_client = build_kgs_client(settings)
tsm_client = build_tsm_client(settings)


@contextmanager
def _db():
    """Соединение с общей БД на время запроса; 503 без настроенного DSN."""
    if not settings.db_dsn:
        raise HTTPException(
            status_code=503,
            detail="DB_DSN не задан — операции с БД недоступны (строгий режим)")
    db = PortalDB(settings.db_dsn)
    try:
        yield db
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.db_dsn:
        try:
            db = PortalDB(settings.db_dsn)
            db.ensure_schema()
            interrupted = db.mark_interrupted()
            db.close()
            if interrupted:
                logger.warning(
                    "Помечено interrupted после перезапуска: %d", interrupted)
            logger.info("Схема portal_runs готова (DSN настроен)")
        except Exception as exc:                       # noqa: BLE001
            logger.warning("БД недоступна на старте: %s", exc)
    else:
        logger.warning("DB_DSN не задан — портал работает без БД")
    yield


app = FastAPI(
    title="AutoRefer Portal",
    description=(
        "Оркестратор и главное приложение AutoRefer: сквозной сценарий "
        "текст → KWE (термины) → KGS (реферат; внутри зовёт TSM) → БД; "
        "эксперименты над выборкой корпуса; управление калибровкой TSM. "
        "Portal не считает метрики и не грузит модели."
    ),
    version=VERSION,
    lifespan=lifespan,
)


@app.exception_handler(UpstreamError)
async def _upstream_error(request, exc: UpstreamError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(psycopg.Error)
async def _db_error(request, exc: psycopg.Error):
    return JSONResponse(
        status_code=503, content={"detail": f"БД недоступна: {exc}"})


# ────────────────────────────────────────────────────────────────────────
# Здоровье и индикаторы (§7)
# ────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["health"],
         summary="Живость портала (быстрая, без опроса соседей)")
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", version=VERSION,
        db="configured" if settings.db_dsn else "not_configured")


@app.get("/api/services", response_model=ServicesResponse, tags=["health"],
         summary="Индикаторы доступности KWE/KGS/TSM и БД")
def services() -> ServicesResponse:
    return ServicesResponse(**check_services(settings))


# ────────────────────────────────────────────────────────────────────────
# Корпус (§8)
# ────────────────────────────────────────────────────────────────────────

@app.get("/api/publications", response_model=PublicationList, tags=["corpus"],
         summary="Лёгкий список публикаций для выбора подвыборки")
def publications(
    source: Optional[str] = Query(
        default=None,
        description="publications.source; по умолчанию целевой корпус "
                    "(480), пустая строка — без фильтра"),
    tag: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> PublicationList:
    if source is None:
        source = settings.default_source
    source_filter = source or None          # "" → все источники
    with _db() as db:
        total = db.count_publications_filtered(source=source_filter, tag=tag)
        items = db.list_publications(
            source=source_filter, tag=tag, limit=limit, offset=offset)
    return PublicationList(total=total, items=items)


# ────────────────────────────────────────────────────────────────────────
# Прогоны: история (Ф0) и запуск (Ф1 → 501)
# ────────────────────────────────────────────────────────────────────────

@app.get("/api/runs", response_model=RunList, tags=["runs"],
         summary="История прогонов из БД")
def list_runs(
    kind: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    parent_id: Optional[int] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> RunList:
    with _db() as db:
        total, rows = db.list_runs(
            kind=kind, status=status, parent_id=parent_id,
            limit=limit, offset=offset)
    return RunList(total=total, items=[run_row_to_info(r) for r in rows])


@app.get("/api/runs/{run_id}", response_model=RunInfo, tags=["runs"],
         summary="Состояние и результат прогона")
def get_run(run_id: int) -> RunInfo:
    with _db() as db:
        row = db.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Прогон {run_id} не найден")
    return RunInfo(**run_row_to_info(row))


@app.post("/api/runs", response_model=RunAccepted, status_code=202,
          tags=["runs"],
          summary="Одиночный прогон сквозного сценария (в фоне)")
def create_run(request: RunRequest,
               background_tasks: BackgroundTasks) -> RunAccepted:
    """Принять прогон: строка в portal_runs (pending) + фоновая задача.

    Публикация проверяется до принятия — несуществующий id отклоняется
    сразу (404), а не ошибкой в фоне. Прогресс/итог — GET /api/runs/{id}.
    """
    with _db() as db:
        if (request.publication_id is not None
                and db.get_publication(request.publication_id) is None):
            raise HTTPException(
                status_code=404,
                detail=f"Публикация {request.publication_id} не найдена")
        run_id = db.create_run(
            "single",
            config=request.config.model_dump(mode="json"),
            publication_id=request.publication_id,
        )
    background_tasks.add_task(run_single_task, run_id, request)
    return RunAccepted(run_id=run_id)


@app.post("/api/runs/{run_id}/cancel", response_model=RunAccepted,
          tags=["runs"],
          summary="Мягкая отмена прогона (на границе шага/документа)")
def cancel_run(run_id: int) -> RunAccepted:
    with _db() as db:
        row = db.get_run(run_id)
        if row is None:
            raise HTTPException(status_code=404,
                                detail=f"Прогон {run_id} не найден")
        if not db.cancel_run(run_id):
            raise HTTPException(
                status_code=409,
                detail=f"Прогон {run_id} уже завершён ({row['status']})")
    return RunAccepted(run_id=run_id, status="cancelled")


# ────────────────────────────────────────────────────────────────────────
# Эксперименты (§5 → Ф3) и калибровка (§6 → Ф4)
# ────────────────────────────────────────────────────────────────────────

@app.post("/api/experiments", response_model=RunAccepted, status_code=202,
          tags=["experiments"],
          summary="Пакетный запуск конфигурации над выборкой (в фоне)")
def create_experiment(request: ExperimentRequest,
                      background_tasks: BackgroundTasks) -> RunAccepted:
    """Применить одну конфигурацию (§4) к подвыборке корпуса (§8) в фоне.

    Выборка резолвится сразу (400 за пустую), список документов передаётся в
    фоновую задачу. Строка эксперимента хранит и конфигурацию, и выборку
    (провенанс §9); прогресс/итог — GET /api/experiments/{id}.
    """
    with _db() as db:
        pub_ids = resolve_selection(db, request.selection)
        if not pub_ids:
            raise HTTPException(
                status_code=400,
                detail="Подвыборка корпуса пуста — уточните source/tag/limit/ids")
        exp_id = db.create_run(
            "experiment",
            config=wrap_experiment_config(request.config, request.selection))
    background_tasks.add_task(
        run_experiment_task, exp_id,
        request.config.model_dump(mode="json"), pub_ids)
    return RunAccepted(run_id=exp_id)


@app.get("/api/experiments/{experiment_id}", response_model=ExperimentDetail,
         tags=["experiments"], summary="Эксперимент и его элементы по документам")
def get_experiment(experiment_id: int) -> ExperimentDetail:
    with _db() as db:
        row = db.get_run(experiment_id)
        if row is None or row["kind"] != "experiment":
            raise HTTPException(status_code=404,
                                detail=f"Эксперимент {experiment_id} не найден")
        _, items = db.list_runs(
            kind="experiment_item", parent_id=experiment_id, limit=100_000)
    return ExperimentDetail(
        experiment=RunInfo(**run_row_to_info(row)),
        items=[RunInfo(**run_row_to_info(r)) for r in reversed(items)])


@app.get("/api/experiments/{experiment_id}/export.csv", tags=["experiments"],
         summary="Выгрузка результатов эксперимента в CSV (§8)")
def export_experiment(experiment_id: int) -> Response:
    with _db() as db:
        row = db.get_run(experiment_id)
        if row is None or row["kind"] != "experiment":
            raise HTTPException(status_code=404,
                                detail=f"Эксперимент {experiment_id} не найден")
        csv_text = experiment_csv(db, experiment_id)
    return Response(
        content=csv_text, media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="experiment_{experiment_id}.csv"'})


@app.post("/api/calibrations", response_model=RunAccepted, status_code=202,
          tags=["calibration"],
          summary="Запуск калибровки профиля через TSM /calibrate (в фоне)")
def create_calibration(request: CalibrationRequest,
                       background_tasks: BackgroundTasks) -> RunAccepted:
    """Запустить калибровку профиля TSM (бриф §6).

    Параметры передаются в TSM ``/calibrate`` как есть (владелец контракта —
    TSM: source/tag выборки пар ОТ–АР + гиперпараметры). Вызов долгий, идёт
    в фоне; статус/итог — GET /api/runs/{id}; готовый профиль появится в
    /api/profiles.
    """
    params = request.model_dump()
    with _db() as db:
        cal_id = db.create_run("calibration", config=params)
    background_tasks.add_task(run_calibration_task, cal_id, params)
    return RunAccepted(run_id=cal_id)


# ────────────────────────────────────────────────────────────────────────
# Справочники-прокси (portal не считает и не грузит — только показывает)
# ────────────────────────────────────────────────────────────────────────

@app.get("/api/kwe/methods", tags=["reference"],
         summary="Методы извлечения KWE (прокси GET /methods)")
def kwe_methods():
    return kwe_client.methods()


@app.get("/api/kgs/models", tags=["reference"],
         summary="Модели генерации KGS (прокси GET /models)")
def kgs_models(backend: Optional[str] = Query(default=None)):
    return kgs_client.models(backend)


@app.get("/api/kgs/registries", tags=["reference"],
         summary="Реестры инструкций ι и форматов f KGS")
def kgs_registries():
    return kgs_client.registries()


@app.post("/api/kgs/load_model", tags=["reference"],
          summary="Загрузка модели в KGS (portal сам модели не грузит)")
def kgs_load_model(request: LoadModelRequest):
    return kgs_client.load_model(request.model, request.backend)


@app.get("/api/profiles", tags=["reference"],
         summary="Калибровочные профили TSM (прокси GET /profiles)")
def tsm_profiles():
    return tsm_client.profiles()


@app.get("/api/profiles/{profile_id}", tags=["reference"],
         summary="Полный профиль TSM")
def tsm_profile(profile_id: str):
    return tsm_client.profile(profile_id)


# ────────────────────────────────────────────────────────────────────────
# Операторский интерфейс (Ф2; в Ф0 — заглавная страница с индикаторами)
# ────────────────────────────────────────────────────────────────────────

if _WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(_WEB_DIR / "index.html")


@app.get("/history", include_in_schema=False)
def history_page() -> FileResponse:
    return FileResponse(_WEB_DIR / "history.html")


@app.get("/experiments", include_in_schema=False)
def experiments_page() -> FileResponse:
    return FileResponse(_WEB_DIR / "experiments.html")


@app.get("/calibration", include_in_schema=False)
def calibration_page() -> FileResponse:
    return FileResponse(_WEB_DIR / "calibration.html")
