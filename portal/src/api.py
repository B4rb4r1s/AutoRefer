"""api.py — FastAPI портала: оркестрация, история, справочники, индикаторы.

Статус Ф6 (все фазы брифа): задел движка Главы 4 (§9) — факторный перебор
конфигураций (``/api/studies``) с идемпотентным/возобновляемым раннером,
провенансом и сводками модель×режим (экспорт CSV/Markdown/LaTeX); плюс
индикаторы и гейтинг Ф5, калибровка Ф4, эксперименты Ф3, сквозной прогон Ф1.
Portal оркеструет готовые сервисы, не считает метрики и не грузит модели.

Соглашения об ошибках: недоступный сосед → 502 (UpstreamError), проблемы
БД → 503 (psycopg.Error или отсутствие DB_DSN).
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from urllib.parse import quote
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Optional

import psycopg
from fastapi import (BackgroundTasks, FastAPI, File, Form, HTTPException, Query,
                     UploadFile)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .clients import (UpstreamError, build_kgs_client, build_kwe_client,
                      build_tsm_client)
from .config import settings
from .db import PortalDB, run_row_to_info
from .health import check_services
from .experiments import (inner_config, resolve_selection,
                          wrap_experiment_config)
from .results import (experiment_csv, runs_export_csv, study_provenance,
                      study_rows_to_csv, validation_csv, write_study_tables,
                      write_validation_tables)
from .expert import (DEFAULT_CRITERIA, DEFAULT_DEFECTS, build_ranking_sample,
                     build_sample, expert_order, ranking_sample_stats,
                     resolve_sizes, sample_stats)
from .questionnaire import (ORIGINAL_MODES, apply_answers,
                            apply_ranking_answers, parse_markdown,
                            parse_ranking_markdown, render_markdown,
                            render_ranking_markdown)
from .ingest import batch_dir, read_item_text
from .schemas import (CalibrationRequest, DataOverview, DeletePreview,
                      ExperimentDetail, ExperimentRequest, ExpertRatingRequest,
                      ExpertStudyDetail, ExpertStudyInfo, ExpertStudyRequest,
                      HealthResponse, IngestCommitRequest, IngestDetail,
                      IngestScanRequest, LoadModelRequest, PublicationDetail,
                      PublicationList, PublicationsDeleteRequest, RunAccepted,
                      ExpertRankingRequest, QuestionnaireImport, RunInfo,
                      RunList, RunRequest, RunsDeleteRequest, RunsSelection,
                      ServicesResponse, StudyDetail, StudyRequest)
from .study import build_grid, study_summary
from .tasks import (run_calibration_task, run_experiment_task,
                    run_ingest_commit_task, run_ingest_preview_task,
                    run_single_task, run_study_task)

logger = logging.getLogger("portal")

VERSION = "0.9.0-ingest"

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


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Минимальный Prometheus-эндпоинт: снимает шум `GET /metrics 404` от
    внешнего мониторинга и даёт базовые показатели живости портала."""
    body = (
        "# HELP portal_up Portal availability\n"
        "# TYPE portal_up gauge\n"
        "portal_up 1\n"
        "# HELP portal_db_configured Whether DB_DSN is set\n"
        "# TYPE portal_db_configured gauge\n"
        f"portal_db_configured {1 if settings.db_dsn else 0}\n"
        f'portal_info{{version="{VERSION}"}} 1\n'
    )
    return Response(content=body, media_type="text/plain; version=0.0.4")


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


# ────────────────────────────────────────────────────────────────────────
# Задел движка Главы 4 (§9): факторный перебор — исследования (studies)
# ────────────────────────────────────────────────────────────────────────

@app.post("/api/studies", response_model=RunAccepted, status_code=202,
          tags=["studies"],
          summary="Факторный перебор конфигураций над выборкой (§9)")
def create_study(request: StudyRequest,
                 background_tasks: BackgroundTasks) -> RunAccepted:
    """Запустить исследование: декартово произведение осей × выборка, в фоне.

    Строка исследования хранит дизайн, выборку и снимок доступности сервисов
    (провенанс §9). Пустая выборка или пустая сетка отклоняются (400).
    """
    factors = request.design.factors()
    try:
        grid = build_grid(request.base, factors)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    with _db() as db:
        pub_ids = resolve_selection(db, request.selection)
        if not pub_ids:
            raise HTTPException(status_code=400, detail="Подвыборка корпуса пуста")
        if not grid:
            raise HTTPException(status_code=400, detail="Сетка конфигураций пуста")
        provenance = {
            "base": request.base.model_dump(mode="json"),
            "design": factors,
            "selection": request.selection.model_dump(mode="json"),
            "grid_size": len(grid),
            "portal_version": VERSION,
            "services": check_services(settings),
        }
        study_id = db.create_run("study", config=provenance)
    background_tasks.add_task(
        run_study_task, study_id,
        request.base.model_dump(mode="json"), factors, pub_ids)
    return RunAccepted(run_id=study_id)


@app.post("/api/studies/preview", tags=["studies"],
          summary="Реальный размер сетки конфигураций (после дедупликации осей)")
def preview_study(request: StudyRequest) -> dict:
    """Сколько УНИКАЛЬНЫХ конфигураций даст дизайн — для превью в UI.

    Нерелевантные в режиме оси схлопываются (без КС метод извлечения не влияет;
    без итераций нет ревизии/T_max), поэтому число может быть меньше
    произведения уровней. БД не нужна.
    """
    try:
        grid = build_grid(request.base, request.design.factors())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"grid_size": len(grid)}


@app.get("/api/studies/{study_id}", response_model=StudyDetail, tags=["studies"],
         summary="Исследование, его конфигурации и сводка модель×режим")
def get_study(study_id: int) -> StudyDetail:
    with _db() as db:
        row = db.get_run(study_id)
        if row is None or row["kind"] != "study":
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        _, exps = db.list_runs(kind="experiment", parent_id=study_id, limit=100_000)
        # Живая сводка (пока идёт) — в result попадёт финальная.
        if not row.get("result"):
            summary = study_summary(db, study_id)
            row = {**row, "result": {**(row.get("result") or {}), **summary}}
    return StudyDetail(
        study=RunInfo(**run_row_to_info(row)),
        experiments=[RunInfo(**run_row_to_info(e)) for e in reversed(exps)])


@app.get("/api/studies/{study_id}/export.csv", tags=["studies"],
         summary="Сводная таблица модель×режим в CSV (§9)")
def export_study(study_id: int) -> Response:
    with _db() as db:
        row = db.get_run(study_id)
        if row is None or row["kind"] != "study":
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        csv_text = study_rows_to_csv(study_summary(db, study_id)["rows"])
    return Response(
        content=csv_text, media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="study_{study_id}_summary.csv"'})


@app.get("/api/studies/{study_id}/provenance.json", tags=["studies"],
         summary="Провенанс исследования: что, чем, над чем и что вышло (§9)")
def export_study_provenance(study_id: int) -> Response:
    """Скачать полную запись исследования одним JSON.

    Тот же файл кладётся в `results/study_<id>/provenance.json`; эндпоинт нужен,
    когда до файловой системы портала (в контейнере) доступа нет.
    """
    with _db() as db:
        row = db.get_run(study_id)
        if row is None or row["kind"] != "study":
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        data = study_provenance(db, study_id)
    return Response(
        content=json.dumps(data, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition":
                 f'attachment; filename="study_{study_id}_provenance.json"'})


@app.post("/api/studies/{study_id}/tables", tags=["studies"],
          summary="Перезаписать сводные таблицы исследования на диск (§8)")
def write_study_tables_now(study_id: int) -> dict:
    """Регенерировать таблицы в results/ из БД.

    Таблицы — производные от БД, поэтому восстановимы в любой момент: если
    расчёт прервался и файлы не записались, их не нужно пересчитывать заново.
    """
    with _db() as db:
        row = db.get_run(study_id)
        if row is None or row["kind"] != "study":
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        paths = write_study_tables(db, study_id, settings.results_dir)
    return {"study_id": study_id, "tables": {k: str(v) for k, v in paths.items()}}


@app.post("/api/studies/{study_id}/resume", response_model=RunAccepted,
          status_code=202, tags=["studies"],
          summary="Возобновить исследование (пропустить уже посчитанное, §9)")
def resume_study(study_id: int,
                 background_tasks: BackgroundTasks) -> RunAccepted:
    """Перезапустить перебор по сохранённому дизайну: завершённые конфигурации
    и документы пропускаются (идемпотентность), недоделанные — продолжаются."""
    with _db() as db:
        row = db.get_run(study_id)
        if row is None or row["kind"] != "study":
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        prov = row["config"] or {}
        pub_ids = resolve_selection(db, _selection_from(prov))
        if not pub_ids:
            raise HTTPException(status_code=400, detail="Подвыборка корпуса пуста")
    background_tasks.add_task(
        run_study_task, study_id,
        prov.get("base", {}), prov.get("design", {}), pub_ids)
    return RunAccepted(run_id=study_id)


def _selection_from(provenance: dict):
    from .schemas import CorpusSelection
    return CorpusSelection(**(provenance.get("selection") or {}))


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
# Данные: обзор БД, выгрузка и уборка, браузер корпуса
#
# Ограничения удаления зашиты в SQL (portal/src/db.py): публикации — только
# source='portal', рефераты — только abstract_type='machine'. Исследовательский
# корпус и авторские рефераты недостижимы для удаления через портал.
# ────────────────────────────────────────────────────────────────────────

@app.get("/api/data/overview", response_model=DataOverview, tags=["data"],
         summary="Счётчики по таблицам общей БД")
def data_overview() -> DataOverview:
    with _db() as db:
        return DataOverview(**db.overview())


@app.post("/api/data/runs/export.csv", tags=["data"],
          summary="Выгрузка выделенных прогонов в CSV")
def export_runs(request: RunsSelection) -> Response:
    with _db() as db:
        rows = db.list_runs_by_ids(request.run_ids)
    if not rows:
        raise HTTPException(status_code=404, detail="Прогоны не найдены")
    return Response(
        content=runs_export_csv(rows), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="runs.csv"'})


@app.post("/api/data/runs/delete", response_model=DeletePreview, tags=["data"],
          summary="Удалить выделенные прогоны (по умолчанию — предпросмотр)")
def delete_runs(request: RunsDeleteRequest) -> DeletePreview:
    """Удаление прогонов; потомки (study→experiment→item) уходят каскадом.

    По умолчанию ``dry_run=true`` — только подсчёт: оператор должен увидеть,
    что выбор одного исследования тянет за собой сотни элементов. Машинные
    рефераты и метрики удаляются лишь при ``with_results=true``.
    """
    with _db() as db:
        tree = db.collect_run_tree(request.run_ids)
        if not tree:
            raise HTTPException(status_code=404, detail="Прогоны не найдены")

        by_kind: dict = {}
        for row in tree:
            by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + 1
        abstract_ids = [
            (row.get("result") or {}).get("abstract_id") for row in tree]
        abstract_ids = [a for a in abstract_ids if a is not None]

        abstracts = metrics = 0
        if request.with_results:
            abstracts, metrics = db.count_machine_abstracts(abstract_ids)

        if request.dry_run:
            return DeletePreview(
                dry_run=True, runs=len(tree), runs_by_kind=by_kind,
                abstracts=abstracts, metrics=metrics)

        # Сначала рефераты (метрики уйдут каскадом), затем сами прогоны:
        # обратный порядок потерял бы abstract_id из result.
        if request.with_results:
            abstracts = db.delete_machine_abstracts(abstract_ids)
        deleted = db.delete_runs(request.run_ids)
        logger.warning("Удалено прогонов: %d (в дереве %d), машинных рефератов: %d",
                       deleted, len(tree), abstracts)
        return DeletePreview(
            dry_run=False, runs=len(tree), runs_by_kind=by_kind,
            abstracts=abstracts, metrics=metrics)


@app.post("/api/data/publications/delete", response_model=DeletePreview,
          tags=["data"],
          summary="Удалить публикации портала (корпус защищён)")
def delete_publications(request: PublicationsDeleteRequest) -> DeletePreview:
    """Удаление только тех публикаций, которые создал портал (source='portal').

    Записи корпуса пропускаются и возвращаются счётчиком ``protected`` —
    ограничение в SQL, обойти его через API невозможно. Термины, рефераты и
    метрики удаляемых публикаций уходят каскадом.
    """
    with _db() as db:
        preview = db.count_portal_publications(request.publication_ids)
        if request.dry_run:
            return DeletePreview(dry_run=True, **preview)
        deleted = db.delete_portal_publications(request.publication_ids)
        logger.warning("Удалено публикаций портала: %d (защищено: %d)",
                       deleted, preview["protected"])
        return DeletePreview(dry_run=False, **{**preview,
                                               "publications": deleted})


@app.get("/api/data/publications/{publication_id}",
         response_model=PublicationDetail, tags=["data"],
         summary="Карточка документа: тексты, термины, рефераты, метрики")
def publication_detail(
    publication_id: int,
    abstracts_limit: int = Query(
        default=20, ge=1, le=200,
        description="сколько рефератов показать (свежие сверху)"),
    keywords_per_method: int = Query(
        default=50, ge=1, le=500,
        description="сколько извлечённых терминов на метод (топ по весу)"),
) -> PublicationDetail:
    """Карточка документа с ограничениями (полные числа — в полях *_total).

    Документ корпуса накапливает результаты всех прогонов; без лимитов ответ
    достигал мегабайтов, а страница — десятков тысяч узлов DOM.
    """
    with _db() as db:
        card = db.publication_card(publication_id, abstracts_limit,
                                   keywords_per_method)
    if card is None:
        raise HTTPException(status_code=404,
                            detail=f"Публикация {publication_id} не найдена")

    pub = card["publication"]
    return PublicationDetail(
        id=pub["id"], title=pub["title"], source=pub.get("source"),
        tag=pub.get("tag"), full_text=pub.get("full_text"),
        clean_text=pub.get("clean_text"),
        keywords=[{"word": k["word"], "source": k["source"],
                   "weight": k.get("weight"), "method": k.get("method")}
                  for k in card["keywords"]],
        abstracts=[{
            "id": a["id"], "abstract_type": a["abstract_type"], "text": a["text"],
            "model_name": a.get("model_name"), "model_version": a.get("model_version"),
            "keywords_config": a.get("keywords_config"),
            "created_at": (a["created_at"].isoformat()
                           if a.get("created_at") else None),
        } for a in card["abstracts"]],
        metrics=[{"comparison_type": m["comparison_type"],
                  "metric_name": m["metric_name"],
                  "metric_value": m["metric_value"],
                  "abstract_id": m.get("abstract_id"),
                  "compared_with_abstract_id": m.get("compared_with_abstract_id")}
                 for m in card["metrics"]],
        abstracts_total=card["abstracts_total"],
        metrics_total=card["metrics_total"],
        keywords_total=card["keywords_total"],
        deletable=(pub.get("source") == "portal"),
    )


# ────────────────────────────────────────────────────────────────────────
# Загрузка документов в корпус (фича ingest): PDF → предпросмотр → корпус
#
# Разбор — лёгкий модуль data/ingest.py (текст + инлайн-таблицы Markdown +
# очистка). Два шага: предпросмотр (разбор в стейджинг, без записи) →
# подтверждение (запись выбранного в publications, дедуп по content_hash).
# Оба шага — в фоне, статус в portal_runs (kind=ingest / ingest_item).
# ────────────────────────────────────────────────────────────────────────

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK = 1 << 20


def _safe_name(name: Optional[str]) -> str:
    base = Path(name or "file.pdf").name
    return _SAFE_NAME_RE.sub("_", base)[:120] or "file.pdf"


@app.post("/api/data/ingest/preview/upload", response_model=RunAccepted,
          status_code=202, tags=["ingest"],
          summary="Предпросмотр загрузки: разобрать присланные PDF (в БД не пишет)")
async def ingest_preview_upload(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="PDF-файлы"),
    with_tables: bool = Form(True),
) -> RunAccepted:
    """Принять PDF, сохранить в стейджинг и разобрать в фоне (предпросмотр)."""
    pdfs = [f for f in files if (f.filename or "").lower().endswith(".pdf")]
    if not pdfs:
        raise HTTPException(status_code=422, detail="Нужны PDF-файлы (.pdf)")
    if len(pdfs) > settings.ingest_max_files:
        raise HTTPException(
            status_code=413,
            detail=f"Слишком много файлов (> {settings.ingest_max_files})")

    with _db() as db:
        run_id = db.create_run(
            "ingest", config={"mode": "upload", "n_files": len(pdfs),
                              "with_tables": with_tables})

    raw_dir = batch_dir(settings.ingest_dir, run_id) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    limit = settings.ingest_max_file_mb * 1024 * 1024
    sources: list[tuple[str, str]] = []
    for i, uf in enumerate(pdfs):
        dest = raw_dir / f"{i}_{_safe_name(uf.filename)}"
        size = 0
        too_big = False
        with dest.open("wb") as out:
            while chunk := await uf.read(_CHUNK):
                size += len(chunk)
                if size > limit:                        # защита от гигантских файлов
                    too_big = True
                    break
                out.write(chunk)
        if too_big:
            dest.unlink(missing_ok=True)
            logger.warning("Загрузка %d: файл %s превысил лимит, пропущен",
                           run_id, uf.filename)
            continue
        sources.append((str(dest), uf.filename or dest.name))

    if not sources:
        raise HTTPException(status_code=413, detail="Все файлы превысили лимит размера")
    background_tasks.add_task(run_ingest_preview_task, run_id, sources, with_tables)
    return RunAccepted(run_id=run_id)


@app.post("/api/data/ingest/preview/scan", response_model=RunAccepted,
          status_code=202, tags=["ingest"],
          summary="Предпросмотр загрузки: разобрать PDF из каталога на сервере")
def ingest_preview_scan(request: IngestScanRequest,
                        background_tasks: BackgroundTasks) -> RunAccepted:
    """Разобрать PDF из каталога на сервере (в пределах разрешённого корня)."""
    root = settings.ingest_allowed_root
    if not root:
        raise HTTPException(
            status_code=403,
            detail="Режим каталога отключён (PORTAL_INGEST_ALLOWED_ROOT не задан)")
    target = Path(request.dir_path).expanduser().resolve()
    root_p = Path(root).expanduser().resolve()
    if target != root_p and root_p not in target.parents:
        raise HTTPException(status_code=400,
                            detail="Каталог вне разрешённого корня")
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Каталог не найден")

    pdfs = sorted(target.rglob("*.pdf"))[: settings.ingest_max_files]
    if not pdfs:
        raise HTTPException(status_code=400, detail="PDF в каталоге не найдены")

    with _db() as db:
        run_id = db.create_run(
            "ingest", config={"mode": "scan", "dir": str(target),
                              "n_files": len(pdfs), "with_tables": request.with_tables})
    sources = [(str(p), p.name) for p in pdfs]
    background_tasks.add_task(run_ingest_preview_task, run_id, sources,
                             request.with_tables)
    return RunAccepted(run_id=run_id)


@app.get("/api/data/ingest/{run_id}", response_model=IngestDetail,
         tags=["ingest"], summary="Партия загрузки: манифест разбора + записанные документы")
def get_ingest(run_id: int) -> IngestDetail:
    with _db() as db:
        row = db.get_run(run_id)
        if row is None or row["kind"] != "ingest":
            raise HTTPException(status_code=404,
                                detail=f"Партия загрузки {run_id} не найдена")
        _, items = db.list_runs(kind="ingest_item", parent_id=run_id, limit=100_000)
    return IngestDetail(
        ingest=RunInfo(**run_row_to_info(row)),
        items=[RunInfo(**run_row_to_info(i)) for i in reversed(items)])


@app.get("/api/data/ingest/{run_id}/text/{idx}", tags=["ingest"],
         summary="Полный очищенный текст документа партии (для предпросмотра/правки)")
def ingest_item_text(run_id: int, idx: int):
    """Текст одного разобранного документа из стейджинга — как ляжет в clean_text."""
    with _db() as db:
        row = db.get_run(run_id)
        if row is None or row["kind"] != "ingest":
            raise HTTPException(status_code=404,
                                detail=f"Партия загрузки {run_id} не найдена")
        manifest = (row.get("result") or {}).get("manifest") or []
    text = read_item_text(run_id, idx, manifest, settings.ingest_dir)
    if text is None:
        raise HTTPException(status_code=404,
                            detail="Документ не найден или стейджинг утерян")
    entry = next((e for e in manifest if e.get("idx") == idx), {})
    return {"idx": idx, "filename": entry.get("filename"),
            "title": entry.get("title"), "problem_chars": entry.get("problem_chars", 0),
            "text": text}


@app.post("/api/data/ingest/{run_id}/commit", response_model=RunAccepted,
          status_code=202, tags=["ingest"],
          summary="Подтвердить загрузку выбранных документов в корпус")
def commit_ingest(run_id: int, request: IngestCommitRequest,
                  background_tasks: BackgroundTasks) -> RunAccepted:
    """Записать выбранные документы партии в корпус (дедуп по content_hash)."""
    source = request.source.strip()
    if not source:
        raise HTTPException(status_code=422, detail="Нужно имя набора (source)")
    with _db() as db:
        row = db.get_run(run_id)
        if row is None or row["kind"] != "ingest":
            raise HTTPException(status_code=404,
                                detail=f"Партия загрузки {run_id} не найдена")
        if not (row.get("result") or {}).get("manifest"):
            raise HTTPException(status_code=409,
                                detail="Предпросмотр ещё не готов")
    selection = {it.idx: {"include": it.include, "title": it.title, "text": it.text}
                 for it in request.items}
    background_tasks.add_task(run_ingest_commit_task, run_id, source,
                             request.tag, selection)
    return RunAccepted(run_id=run_id)


# ────────────────────────────────────────────────────────────────────────
# Экспертная валидация метрики (§ 4.3.4)
#
# Portal отбирает выборку, ведёт анонимное слепое оценивание и хранит оценки.
# Статистику (согласие экспертов, корреляции с метрикой) считает TSM — граница
# «portal не считает метрики» сохраняется.
# ────────────────────────────────────────────────────────────────────────

def _study_info(row: dict) -> ExpertStudyInfo:
    created = row.get("created_at")
    return ExpertStudyInfo(
        study_id=row["id"], label=row.get("label"), status=row["status"],
        kind=row.get("kind") or "rating",
        items_count=row.get("items_count") or 0,
        experts_count=row.get("experts_count") or 0,
        ratings_count=row.get("ratings_count") or 0,
        design=row.get("design") or {},
        created_at=created.isoformat() if created is not None else None)


def _scope_label(study_id, source, full) -> str:
    """Человекочитаемый источник выборки — для предпросмотра/провенанса."""
    base = f"исследование #{study_id}" if study_id is not None \
        else (f"корпус source={source}" if source else "весь корпус")
    return base + (" · полностью" if full else "")


def _scope_hint(study_id) -> str:
    return (f"в исследовании #{study_id}" if study_id is not None
            else "под заданный фильтр корпуса")


@app.post("/api/expert-studies/preview", tags=["expert"],
          summary="Предпросмотр объёма выборки без записи в БД")
def preview_expert_sample(request: ExpertStudyRequest):
    """Сколько позиций даст текущий дизайн и хватит ли материала в корпусе."""
    if request.kind == "ranking":
        rd = request.ranking
        src = None if rd.study_id is not None else rd.source
        with _db() as db:
            pool = db.ranking_pool(source=src, study_id=rd.study_id)
            docs = build_ranking_sample(
                pool, documents=rd.documents, per_document=rd.per_document,
                distinct_models=rd.distinct_models, seed=rd.seed, full=rd.full)
        return {"kind": "ranking",
                "scope": _scope_label(rd.study_id, src, rd.full),
                "pool": {"candidates": len(pool)},
                "sample": ranking_sample_stats(docs)}

    d = request.design
    src = None if d.study_id is not None else d.source
    core_n, strata_n, anchors_n = resolve_sizes(d.core, d.strata, d.anchors, d.total)
    with _db() as db:
        pool = db.expert_sampling_pool(source=src, study_id=d.study_id)
        authors = ([] if d.full
                   else db.expert_author_pool(source=src, study_id=d.study_id))
        items = build_sample(pool, authors, core=d.core, strata=d.strata,
                             anchors=d.anchors, total=d.total,
                             min_per_class=d.min_per_class, seed=d.seed, full=d.full)
    return {"kind": "rating",
            "scope": _scope_label(d.study_id, src, d.full),
            "sizes": {"core": core_n, "strata": strata_n, "anchors": anchors_n,
                      "total": core_n + strata_n + anchors_n},
            "pool": {"machine": len(pool), "author": len(authors)},
            "sample": sample_stats(items)}


@app.post("/api/expert-studies", response_model=ExpertStudyDetail,
          status_code=201, tags=["expert"],
          summary="Создать исследование: отобрать выборку и завести экспертов")
def create_expert_study(request: ExpertStudyRequest) -> ExpertStudyDetail:
    """Отбор детерминирован seed: тот же дизайн даёт ту же выборку.

    Каждое исследование независимо — своя случайная выборка, свои параметры и
    своя группа экспертов (можно провести пилот, затем основной опрос).
    """
    if request.kind == "ranking":
        return _create_ranking_study(request)

    d = request.design
    src = None if d.study_id is not None else d.source
    with _db() as db:
        pool = db.expert_sampling_pool(source=src, study_id=d.study_id)
        authors = ([] if d.full
                   else db.expert_author_pool(source=src, study_id=d.study_id))
        items = build_sample(pool, authors, core=d.core, strata=d.strata,
                             anchors=d.anchors, total=d.total,
                             min_per_class=d.min_per_class, seed=d.seed, full=d.full)
        if not items:
            raise HTTPException(
                status_code=400,
                detail="Выборка пуста: нет завершённых прогонов с диагнозом "
                       + _scope_hint(d.study_id))

        design = {
            **d.model_dump(mode="json"),
            "criteria": request.criteria or DEFAULT_CRITERIA,
            "defects": request.defects or DEFAULT_DEFECTS,
            "sizes": dict(zip(("core", "strata", "anchors"),
                              resolve_sizes(d.core, d.strata, d.anchors, d.total))),
            "sample": sample_stats(items),
            "portal_version": VERSION,
        }
        study_id = db.create_expert_study(request.label, design, kind="rating")
        item_ids = db.add_expert_items(study_id, items)
        orders = {code: expert_order(item_ids, d.seed, code)
                  for code in request.experts}
        db.add_experts(study_id, request.experts, orders)
    return get_expert_study(study_id)


def _create_ranking_study(request: ExpertStudyRequest) -> ExpertStudyDetail:
    """Создать ranking-исследование: документы с наборами рефератов."""
    rd = request.ranking
    src = None if rd.study_id is not None else rd.source
    with _db() as db:
        pool = db.ranking_pool(source=src, study_id=rd.study_id)
        docs = build_ranking_sample(
            pool, documents=rd.documents, per_document=rd.per_document,
            distinct_models=rd.distinct_models, seed=rd.seed, full=rd.full)
        if not docs:
            raise HTTPException(
                status_code=400,
                detail="Выборка пуста: нет документов с ≥2 рефератами разных "
                       "моделей " + _scope_hint(rd.study_id))
        design = {
            **rd.model_dump(mode="json"),
            "sample": ranking_sample_stats(docs),
            "portal_version": VERSION,
        }
        study_id = db.create_expert_study(request.label, design, kind="ranking")
        item_ids = db.add_ranking_items(study_id, docs)
        orders = {code: expert_order(item_ids, rd.seed, code)
                  for code in request.experts}
        db.add_experts(study_id, request.experts, orders)
    return get_expert_study(study_id)


@app.get("/api/expert-studies", tags=["expert"],
         summary="Список экспертных исследований")
def list_expert_studies(limit: int = Query(default=100, ge=1, le=500)):
    with _db() as db:
        rows = db.list_expert_studies(limit=limit)
    return {"items": [_study_info(r) for r in rows]}


@app.get("/api/expert-studies/{study_id}", response_model=ExpertStudyDetail,
         tags=["expert"], summary="Исследование: дизайн, выборка, эксперты")
def get_expert_study(study_id: int) -> ExpertStudyDetail:
    with _db() as db:
        row = db.get_expert_study(study_id)
        if row is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        items = db.list_expert_items(study_id)
        experts = db.list_experts(study_id)
    design = row.get("design") or {}
    info = _study_info({**row, "items_count": len(items),
                        "experts_count": len(experts),
                        "ratings_count": sum(e.get("rated") or 0 for e in experts)})
    return ExpertStudyDetail(
        study=info,
        sample={**(design.get("sample") or {}), "items": len(items)},
        experts=[{"code": e["code"], "rated": e.get("rated") or 0,
                  "total": len(items)} for e in experts])


@app.get("/api/expert-studies/{study_id}/worklist", tags=["expert"],
         summary="Позиции для оценивания (анонимно, в порядке эксперта)")
def expert_worklist(study_id: int, expert: str = Query(...)):
    """Слепое предъявление: только тексты и собственные оценки эксперта.

    Ни модель, ни метод извлечения, ни автоматическая оценка сюда не попадают.
    """
    with _db() as db:
        study = db.get_expert_study(study_id)
        if study is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        if not db.expert_order_of(study_id, expert):
            raise HTTPException(
                status_code=404,
                detail=f"Эксперт {expert!r} не числится в исследовании {study_id}")
        if study.get("kind") == "ranking":
            docs = db.ranking_worklist(study_id, expert)
            return {
                "study_id": study_id, "status": study["status"], "kind": "ranking",
                "items": [{
                    "item_id": d["item_id"],
                    "publication_title": d.get("publication_title"),
                    "original_text": d.get("original_text"),
                    "candidates": [{"cand_id": c["cand_id"],
                                    "summary_text": c["summary_text"]}
                                   for c in d["candidates"]],
                    "ranks": d.get("ranks") or {},
                } for d in docs],
            }
        rows = db.expert_worklist(study_id, expert)
    design = study.get("design") or {}
    return {
        "study_id": study_id,
        "status": study["status"],
        "kind": "rating",
        "criteria": design.get("criteria") or DEFAULT_CRITERIA,
        "defects": design.get("defects") or DEFAULT_DEFECTS,
        "items": [{
            "item_id": r["item_id"],
            "publication_title": r.get("publication_title"),
            "original_text": r.get("original_text"),
            "summary_text": r.get("summary_text"),
            "rating": ({
                "coherence": r.get("coherence"), "consistency": r.get("consistency"),
                "fluency": r.get("fluency"), "relevance": r.get("relevance"),
                "defects": r.get("defects") or [], "comment": r.get("comment"),
            } if r.get("coherence") is not None or r.get("defects")
                or r.get("comment") else None),
        } for r in rows],
    }


@app.post("/api/expert-studies/{study_id}/ratings", tags=["expert"],
          summary="Сохранить оценку позиции (по мере заполнения)")
def save_expert_rating(study_id: int, request: ExpertRatingRequest):
    with _db() as db:
        study = db.get_expert_study(study_id)
        if study is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        if study["status"] == "closed":
            raise HTTPException(status_code=409,
                                detail="Исследование закрыто для правок")
        saved = db.save_expert_rating(
            study_id, request.expert, request.item_id,
            scores={"coherence": request.coherence,
                    "consistency": request.consistency,
                    "fluency": request.fluency, "relevance": request.relevance},
            defects=request.defects, comment=request.comment)
    if not saved:
        raise HTTPException(status_code=404,
                            detail="Неизвестный эксперт или позиция исследования")
    return {"status": "ok", "item_id": request.item_id}


@app.post("/api/expert-studies/{study_id}/rankings", tags=["expert"],
          summary="Сохранить упорядочение набора (ranking)")
def save_expert_ranking(study_id: int, request: ExpertRankingRequest):
    """Записать ранги кандидатов документа (1 — лучший; ничьи допускаются)."""
    with _db() as db:
        study = db.get_expert_study(study_id)
        if study is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        if study["status"] == "closed":
            raise HTTPException(status_code=409,
                                detail="Исследование закрыто для правок")
        saved = db.save_expert_ranking(
            study_id, request.expert, request.item_id,
            ranks=request.ranks, comment=request.comment)
    if not saved:
        raise HTTPException(status_code=404,
                            detail="Неизвестный эксперт или позиция исследования")
    return {"status": "ok", "item_id": request.item_id}


@app.get("/api/expert-studies/{study_id}/ratings", tags=["expert"],
         summary="Все оценки с диагнозом — вход для анализа")
def get_expert_ratings(study_id: int):
    """Сырые данные для статистики (согласие экспертов, корреляции с Q).

    Считать коэффициенты здесь portal не будет — это математика оценки, её
    место в TSM; отсюда данные уходят на анализ.
    """
    with _db() as db:
        if db.get_expert_study(study_id) is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        rows = db.expert_ratings(study_id)
    return {"study_id": study_id, "ratings": rows}


@app.get("/api/expert-studies/{study_id}/questionnaire.md", tags=["expert"],
         summary="Анкета эксперта в Markdown (работа без приложения)")
def expert_questionnaire(
    study_id: int,
    expert: str = Query(...),
    original: str = Query(default="full",
                          description="full | short | none — сколько текста документа включать"),
):
    """Выгрузить анкету: тот же слепой набор позиций, что и в интерфейсе.

    Файл читается и заполняется где угодно, а затем возвращается через
    `POST …/import` — перебивать ответы руками не нужно.
    """
    if original not in ORIGINAL_MODES:
        raise HTTPException(status_code=422,
                            detail=f"original: {' | '.join(ORIGINAL_MODES)}")
    with _db() as db:
        study = db.get_expert_study(study_id)
        if study is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        if not db.expert_order_of(study_id, expert):
            raise HTTPException(
                status_code=404,
                detail=f"Эксперт {expert!r} не числится в исследовании {study_id}")
        if study.get("kind") == "ranking":
            docs = db.ranking_worklist(study_id, expert)
            text = render_ranking_markdown(
                study_id=study_id, expert_code=expert, items=docs,
                study_label=study.get("label"))
        else:
            items = db.expert_worklist(study_id, expert)
            design = study.get("design") or {}
            text = render_markdown(
                study_id=study_id, expert_code=expert, items=items,
                criteria=design.get("criteria") or DEFAULT_CRITERIA,
                defects=design.get("defects") or DEFAULT_DEFECTS,
                study_label=study.get("label"), original=original)
    filename = f"anketa_study{study_id}_{expert}.md"
    return Response(
        content=text, media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition":
                 f'attachment; filename*=UTF-8\'\'{quote(filename)}'})


@app.post("/api/expert-studies/{study_id}/import", tags=["expert"],
          summary="Загрузить заполненную анкету (Markdown)")
def import_expert_questionnaire(study_id: int, request: QuestionnaireImport):
    """Разобрать заполненный файл и записать оценки.

    Исследование и эксперт берутся из служебных меток файла; несовпадение с
    адресом запроса — ошибка, иначе ответы легко уехали бы не туда.
    """
    # Вид анкеты определяем по метке `<!-- kind: ranking -->` в файле.
    is_ranking = "<!-- kind: ranking -->" in request.markdown
    parsed = (parse_ranking_markdown(request.markdown) if is_ranking
              else parse_markdown(request.markdown))
    if parsed["items_found"] == 0:
        raise HTTPException(
            status_code=422,
            detail="В файле не найдено ни одной позиции анкеты — "
                   "похоже, это не выгруженная анкета")
    if parsed["study_id"] is not None and parsed["study_id"] != study_id:
        raise HTTPException(
            status_code=409,
            detail=f"Файл относится к исследованию {parsed['study_id']}, "
                   f"а загружается в {study_id}")

    expert = request.expert or parsed["expert"]
    if not expert:
        raise HTTPException(status_code=422,
                            detail="Не удалось определить эксперта — укажите его явно")
    if request.expert and parsed["expert"] and request.expert != parsed["expert"]:
        raise HTTPException(
            status_code=409,
            detail=f"Файл заполнен экспертом {parsed['expert']!r}, "
                   f"а загружается как {request.expert!r}")

    with _db() as db:
        study = db.get_expert_study(study_id)
        if study is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        if study["status"] == "closed":
            raise HTTPException(status_code=409,
                                detail="Исследование закрыто для правок")
        study_ranking = study.get("kind") == "ranking"
        if is_ranking != study_ranking:
            raise HTTPException(
                status_code=409,
                detail="Тип анкеты не совпадает с типом исследования "
                       f"({'ranking' if study_ranking else 'rating'})")
        if is_ranking:
            result = apply_ranking_answers(db, study_id, expert, parsed["answers"])
        else:
            result = apply_answers(db, study_id, expert, parsed["answers"])
    return {"study_id": study_id, "expert": expert,
            "items_in_file": parsed["items_found"],
            "filled": len(parsed["answers"]), **result}


@app.post("/api/expert-studies/{study_id}/analysis", tags=["expert"],
          summary="Анализ результатов: согласие экспертов и корреляции (считает TSM)")
def analyze_expert_study(
    study_id: int,
    profile_id: Optional[str] = Query(default=None,
                                      description="по умолчанию — профиль прогонов выборки"),
    scope: str = Query(default="core", description="core | all"),
    method: str = Query(default="spearman", description="spearman | kendall"),
    vote: str = Query(default="majority", description="majority | any"),
    bootstrap: int = Query(default=2000, ge=0, le=20000),
):
    """Собрать выборку и оценки и отправить их в TSM на анализ.

    Portal статистику не считает: коэффициенты согласия и корреляции —
    математика оценки, её место в TSM (граница §1). Здесь только сборка данных.
    """
    with _db() as db:
        study = db.get_expert_study(study_id)
        if study is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        if study.get("kind") == "ranking":
            return _analyze_ranking_study(db, study_id, profile_id, method, bootstrap)
        items = db.list_expert_items(study_id)
        ratings = db.expert_ratings(study_id)
        experts = [e["code"] for e in db.list_experts(study_id)]

    if not items:
        raise HTTPException(status_code=400, detail="В исследовании нет позиций")

    # Профиль: явно заданный либо преобладающий среди прогонов выборки.
    if profile_id is None:
        found = Counter(i["profile_id"] for i in items if i.get("profile_id"))
        if not found:
            raise HTTPException(
                status_code=400,
                detail="Не удалось определить профиль выборки — укажите profile_id")
        profile_id = found.most_common(1)[0][0]

    design = study.get("design") or {}
    defect_map = {d["code"]: d.get("class") for d in (design.get("defects") or [])
                  if d.get("code") and d.get("class")}

    payload = {
        "profile_id": profile_id,
        "items": [{"item_id": i["id"], "abstract_id": i["abstract_id"],
                   "role": i["role"], "class": i["stratum"]} for i in items],
        "ratings": [{"item_id": r["item_id"], "expert": r["expert_code"],
                     "coherence": r["coherence"], "consistency": r["consistency"],
                     "fluency": r["fluency"], "relevance": r["relevance"],
                     "defects": r["defects"] or []}
                    for r in ratings if r["coherence"] is not None
                    or r["consistency"] is not None or r["defects"]],
        "experts": experts,
        "defect_map": defect_map,
        "scope": scope, "method": method, "vote": vote, "bootstrap": bootstrap,
    }
    result = tsm_client.analyze_validation(payload)
    result["study_id"] = study_id
    return result


def _analyze_ranking_study(db, study_id: int, profile_id: Optional[str],
                           method: str, bootstrap: int) -> dict:
    """Сборка данных ranking-исследования и отправка в TSM на анализ."""
    docs = db.ranking_data(study_id)
    if not docs:
        raise HTTPException(status_code=400, detail="В исследовании нет документов")

    if profile_id is None:
        found = Counter(c["diagnosis"].get("profile_id")
                        for d in docs for c in d["candidates"]
                        if (c.get("diagnosis") or {}).get("profile_id"))
        if not found:
            raise HTTPException(
                status_code=400,
                detail="Не удалось определить профиль выборки — укажите profile_id")
        profile_id = found.most_common(1)[0][0]

    payload = {
        "profile_id": profile_id, "method": method, "bootstrap": bootstrap,
        "documents": [{
            "item_id": d["item_id"],
            "candidates": [{"cand_id": c["cand_id"],
                            "abstract_id": c["abstract_id"]}
                           for c in d["candidates"]],
            "rankings": [{"expert": r["expert"], "ranks": r["ranks"]}
                         for r in d["rankings"]],
        } for d in docs],
    }
    result = tsm_client.analyze_ranking(payload)
    result["study_id"] = study_id
    return result


@app.post("/api/expert-studies/{study_id}/tables", tags=["expert"],
          summary="Записать таблицы 4.x.1–4.x.3 и точки рисунка в results/")
def write_expert_tables(
    study_id: int,
    profile_id: Optional[str] = Query(default=None),
    scope: str = Query(default="core"),
    method: str = Query(default="spearman"),
    vote: str = Query(default="majority"),
    bootstrap: int = Query(default=2000, ge=0, le=20000),
):
    """Прогнать анализ и выгрузить его в CSV / Markdown / LaTeX.

    Считает TSM, форматирует portal (это представление, не математика).
    """
    analysis = analyze_expert_study(study_id, profile_id=profile_id, scope=scope,
                                    method=method, vote=vote, bootstrap=bootstrap)
    paths = write_validation_tables(analysis, study_id, settings.results_dir)
    return {"study_id": study_id,
            "files": {name: str(path) for name, path in paths.items()}}


@app.get("/api/expert-studies/{study_id}/export.csv", tags=["expert"],
         summary="Выгрузка таблицы анализа в CSV")
def export_expert_study(
    study_id: int,
    table: str = Query(default="correlations",
                       description="correlations | agreement | defects | points"),
    profile_id: Optional[str] = Query(default=None),
    scope: str = Query(default="core"),
    method: str = Query(default="spearman"),
    vote: str = Query(default="majority"),
):
    if table not in ("correlations", "agreement", "defects", "points"):
        raise HTTPException(
            status_code=422,
            detail="table: correlations | agreement | defects | points")
    analysis = analyze_expert_study(study_id, profile_id=profile_id, scope=scope,
                                    method=method, vote=vote, bootstrap=0)
    return Response(
        content=validation_csv(analysis, table), media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="expert_study_{study_id}_{table}.csv"'})


@app.delete("/api/expert-studies/{study_id}", tags=["expert"],
            summary="Удалить исследование вместе с выборкой и оценками")
def delete_expert_study(study_id: int):
    """Каскадно удаляет позиции, экспертов и их оценки (например, пилот).

    Рефераты и публикации не трогаются — исследование лишь ссылается на них.
    """
    with _db() as db:
        if not db.delete_expert_study(study_id):
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
    return {"deleted": study_id}


@app.post("/api/expert-studies/{study_id}/status", tags=["expert"],
          summary="Открыть или закрыть исследование")
def set_expert_study_status(study_id: int, status: str = Query(...)):
    if status not in ("draft", "open", "closed"):
        raise HTTPException(status_code=422, detail="status: draft | open | closed")
    with _db() as db:
        if not db.set_expert_study_status(study_id, status):
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
    return {"study_id": study_id, "status": status}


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


@app.get("/api/kgs/deps", tags=["reference"],
         summary="Бэкенды генерации и доступность соседей KGS (прокси GET /deps)")
def kgs_deps():
    """Нужен UI: перечень бэкендов (transformers | ollama | openrouter | dummy)
    для осей «бэкенд · модель» и выбора бэкенда в консоли."""
    return kgs_client.deps()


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

# `no-cache` = браузер обязан ревалидировать ассет (ETag → 304, если не менялся;
# 200 с новым содержимым после пересборки образа). Без этого браузер эвристически
# кэширует статику и после обновления портала отдаёт старый JS/CSS.
_NO_CACHE = {"Cache-Control": "no-cache"}


class _NoCacheStatic(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


if _WEB_DIR.exists():
    app.mount("/static", _NoCacheStatic(directory=str(_WEB_DIR)), name="static")


def _page(name: str) -> FileResponse:
    return FileResponse(_WEB_DIR / name, headers=_NO_CACHE)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return _page("index.html")


@app.get("/history", include_in_schema=False)
def history_page() -> FileResponse:
    return _page("history.html")


@app.get("/experiments", include_in_schema=False)
def experiments_page() -> FileResponse:
    return _page("experiments.html")


@app.get("/calibration", include_in_schema=False)
def calibration_page() -> FileResponse:
    return _page("calibration.html")


@app.get("/studies", include_in_schema=False)
def studies_page() -> FileResponse:
    return _page("studies.html")


@app.get("/data", include_in_schema=False)
def data_page() -> FileResponse:
    return _page("data.html")


@app.get("/expert-studies", include_in_schema=False)
def expert_studies_page() -> FileResponse:
    return _page("expert-studies.html")


@app.get("/expert", include_in_schema=False)
def expert_page() -> FileResponse:
    """Рабочее место эксперта — намеренно без навигации по порталу.

    Эксперт не должен видеть автоматические оценки: увидев Q или класс, он
    перестал бы быть независимым источником суждения.
    """
    return _page("expert.html")
