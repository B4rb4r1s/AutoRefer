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
from typing import Annotated, Literal, Optional

import psycopg
from fastapi import (BackgroundTasks, FastAPI, File, Form, HTTPException, Query,
                     UploadFile)
from fastapi import Path as PathParam
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .clients import (UpstreamError, build_kgs_client, build_kwe_client,
                      build_tsm_client)
from .config import settings
from . import model_storage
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
from .schemas import (CalibrationRequest, CatalogFilters, DataOverview, DeletePreview,
                      ErrorResponse, ExperimentDetail, ExperimentRequest,
                      ExpertRatingRequest,
                      ExpertStudyDetail, ExpertStudyInfo, ExpertStudyRequest,
                      HealthResponse, IngestCommitRequest, IngestDetail,
                      IngestScanRequest, LoadModelRequest, PublicationCatalog, PublicationDetail,
                      PublicationList, PublicationsDeleteRequest, PublicationText, RunAccepted,
                      ExpertRankingRequest, QuestionnaireImport, RunInfo,
                      RunConfig, RunList, RunRequest, RunsDeleteRequest, RunsSelection,
                      ServicesResponse, StudyDetail, StudyRequest, UserConfiguration,
                      UserRunRequest)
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


TAGS_METADATA = [
    {"name": "health",
     "description": "Живость портала и индикаторы доступности соседей. "
                    "Начните интеграцию отсюда: `GET /api/services` "
                    "показывает, какие операции сейчас вообще исполнимы."},
    {"name": "corpus",
     "description": "Чтение корпуса публикаций: перечень для выбора "
                    "подвыборки, по которой запускаются прогоны."},
    {"name": "runs",
     "description": "Одиночный сквозной прогон над одним документом: "
                    "запуск, опрос состояния, мягкая отмена. Главная "
                    "операция для внешней интеграции."},
    {"name": "experiments",
     "description": "Одна конфигурация над выборкой документов: пакетный "
                    "прогон с элементами по документам и выгрузкой в CSV."},
    {"name": "studies",
     "description": "Факторный перебор: декартово произведение осей "
                    "конфигурации × выборка. Идемпотентно возобновляется, "
                    "ведёт провенанс и сводные таблицы."},
    {"name": "calibration",
     "description": "Запуск калибровки профиля TSM. Портал сам не калибрует "
                    "— он вызывает TSM и ведёт состояние задачи."},
    {"name": "data",
     "description": "Обслуживание данных: счётчики по таблицам, выгрузка и "
                    "удаление прогонов, карточка публикации. Удаление "
                    "ограничено на уровне SQL — исследовательский корпус и "
                    "авторские рефераты недостижимы."},
    {"name": "ingest",
     "description": "Пополнение корпуса из PDF: разбор → предпросмотр с "
                    "правкой → фиксация с дедупликацией по хэшу содержимого."},
    {"name": "expert",
     "description": "Экспертная валидация метрики: отбор слепой выборки, "
                    "сбор оценок и ранжирований, анкеты в Markdown, "
                    "статистика согласия (считает TSM) и экспорт таблиц."},
    {"name": "reference",
     "description": "Прокси к справочникам соседей: методы KWE, модели и "
                    "реестры KGS, профили TSM. Нужны, чтобы собрать "
                    "корректную конфигурацию прогона."},
]

# Портал переводит отказ соседа в 502, а проблемы БД — в 503 (обработчики
# исключений ниже). Объявляем их глобально: они возможны почти на любом
# маршруте, и интегратору важно видеть их в схеме.
COMMON_RESPONSES = {
    502: {"model": ErrorResponse,
          "description": "Сосед недоступен или ответил ошибкой (KWE, KGS "
                         "или TSM). Портал не подменяет их ответы — причина "
                         "в `detail`."},
    503: {"model": ErrorResponse,
          "description": "База данных недоступна либо не задан `DB_DSN` "
                         "(строгий режим: портал не уходит в удалённую БД "
                         "самостоятельно)."},
}
ERR_404 = {404: {"model": ErrorResponse,
                 "description": "Объект с таким идентификатором не найден"}}
ERR_400 = {400: {"model": ErrorResponse,
                 "description": "Пустая или противоречивая выборка/параметры"}}
ERR_409 = {409: {"model": ErrorResponse,
                 "description": "Операция неприменима к текущему состоянию "
                                "объекта (например, прогон уже завершён)"}}
ERR_422 = {422: {"model": ErrorResponse,
                 "description": "Запрос не проходит валидацию контракта"}}

# Идентификаторы в пути — общие типы с описанием для OpenAPI.
RunIdPath = Annotated[int, PathParam(
    description="Номер прогона — `run_id` из ответа запускающей операции")]
ExperimentIdPath = Annotated[int, PathParam(
    description="Номер эксперимента — `run_id` из ответа `POST /api/experiments`")]
StudyIdPath = Annotated[int, PathParam(
    description="Номер факторного исследования — `run_id` из ответа `POST /api/studies`")]
IngestIdPath = Annotated[int, PathParam(
    description="Номер партии загрузки — `run_id` из ответа предпросмотра")]
IngestIdxPath = Annotated[int, PathParam(
    description="Порядковый номер документа в партии (`idx` из манифеста)")]
ExpertStudyIdPath = Annotated[int, PathParam(
    description="Номер экспертного исследования (`study_id`); не путать с "
                "факторными исследованиями `/api/studies`")]

app = FastAPI(
    title="AutoRefer Portal — оркестратор автоматического реферирования",
    summary="Единая точка входа: текст статьи → ключевые термины → реферат → "
            "диагностическая оценка качества",
    description=(
        "**Назначение.** Portal связывает три вычислительных сервиса в один "
        "сценарий и ведёт состояние работ в базе данных. Внешней системе "
        "достаточно этого API: обращаться к KWE, KGS и TSM напрямую не нужно.\n\n"
        "**Сквозной сценарий.** `текст → KWE (ключевые термины) → KGS "
        "(реферат; внутри сам зовёт TSM за диагнозом) → запись в БД`. "
        "Результат — реферат, диагностический класс `c1…c7`, метрика "
        "качества `Q ∈ (0, 1]` и вектор отклонений `z`.\n\n"
        "### Модель работы: всё длительное — фоновое\n\n"
        "Генерация реферата языковой моделью занимает от секунд до минут, "
        "поэтому запускающие операции **не ждут результата**:\n\n"
        "1. `POST /api/runs` (или `/api/experiments`, `/api/studies`, "
        "`/api/calibrations`) отвечает `202 Accepted` и возвращает `run_id`;\n"
        "2. клиент опрашивает `GET /api/runs/{run_id}` до статуса `done`, "
        "`error` или `cancelled`; в поле `progress` виден текущий шаг;\n"
        "3. итог (реферат, класс, Q, z, тайминги, траектория итераций) "
        "лежит в поле `result`.\n\n"
        "Рекомендуемый интервал опроса — 2–5 секунд. Состояние хранится в "
        "таблице `portal_runs`, поэтому переживает перезапуск процесса: "
        "повисшие задачи помечаются статусом `interrupted`.\n\n"
        "### Что нужно знать интегратору\n\n"
        "- **Проверьте готовность до запуска.** `GET /api/services` "
        "возвращает состояние KWE, KGS, TSM и БД. Портал гейтит операции по "
        "доступности: без KGS или TSM прогон запускать бессмысленно.\n"
        "- **Конфигурация прогона** (`RunConfig`) собирается из справочников: "
        "методы извлечения — `GET /api/kwe/methods`, модели и бэкенды — "
        "`GET /api/kgs/models` и `GET /api/kgs/deps`, калибровочные профили — "
        "`GET /api/profiles`.\n"
        "- **`profile_id` обязателен для `lang=ru`** — без калибровочного "
        "профиля диагностическая оценка не определена. Для `lang=en` "
        "генерация идёт однопроходно и без диагноза.\n"
        "- **Портал не считает метрики и не грузит модели.** Вся математика "
        "оценки — в TSM, все веса — в KGS. Portal оркеструет и хранит.\n"
        "- **Строгий режим БД.** Без `DB_DSN` портал поднимается, но все "
        "операции с данными отвечают `503`. Это норма, а не сбой.\n\n"
        "### Ошибки\n\n"
        "Любой отказ возвращает JSON вида `{\"detail\": \"…\"}`. Коды: "
        "`400` — пустая выборка или противоречивые параметры, `404` — объект "
        "не найден, `409` — операция неприменима к состоянию объекта, "
        "`422` — запрос не прошёл валидацию, `502` — недоступен сосед "
        "(KWE/KGS/TSM), `503` — недоступна БД.\n\n"
        "**Аутентификации в API нет.** Контур закрывается снаружи — "
        "реверс-прокси, сетевые политики или VPN. Подробнее — в `API.md`."
    ),
    version=VERSION,
    openapi_tags=TAGS_METADATA,
    servers=[
        {"url": "/", "description": "Текущий хост (так открыт этот Swagger)"},
        {"url": "http://portal:8080", "description": "Имя сервиса внутри сети docker compose"},
        {"url": "http://localhost:8080", "description": "Локальный запуск"},
    ],
    lifespan=lifespan,
)


app.include_router(model_storage.router)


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
         summary="Живость портала (быстрая, без опроса соседей)",
         description="Дешёвая проба самого процесса: соседи не опрашиваются, "
                     "БД не дёргается. Годится как liveness-проба. Поле `db` "
                     "показывает лишь то, задан ли `DB_DSN`, — не факт "
                     "соединения; для реального состояния возьмите "
                     "`GET /api/services`.",
         response_description="Портал жив; возвращены его версия и признак "
                              "того, настроена ли БД")
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", version=VERSION,
        db="configured" if settings.db_dsn else "not_configured")


@app.get("/api/services", response_model=ServicesResponse, tags=["health"],
         summary="Индикаторы доступности KWE/KGS/TSM и БД",
         description="Опрашивает `/health` каждого соседа и проверяет "
                     "соединение с БД. **Вызывайте перед запуском прогона:** "
                     "портал гейтит операции по этим индикаторам, и запуск "
                     "при недоступном KGS или TSM обречён. Статус `dummy` "
                     "означает клиент-заглушку (проверка интерфейса без "
                     "реальных сервисов).",
         response_description="По каждому соседу — статус, адрес, задержка "
                              "ответа и пояснение; отдельно состояние БД")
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
         summary="Лёгкий список публикаций для выбора подвыборки",
         description="Постраничный перечень корпуса без полных текстов — "
                     "чтобы собрать `selection` для эксперимента или "
                     "исследования. Полный текст одной публикации отдаёт "
                     "`GET /api/data/publications/{id}`.",
         response_description="Общее число публикаций под фильтром и "
                              "запрошенная страница карточек",
         responses={**COMMON_RESPONSES})
def publications(
    source: Optional[str] = Query(
        default=None,
        description="publications.source; по умолчанию целевой корпус "
                    "(480), пустая строка — без фильтра"),
    tag: Optional[str] = Query(default=None,
                               description="publications.tag (научная область)"),
    limit: int = Query(default=50, ge=1, le=1000, description="размер страницы"),
    offset: int = Query(default=0, ge=0, description="сдвиг от начала списка"),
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
         summary="История прогонов из БД",
         description="Все виды работ лежат в одной таблице и различаются "
                     "полем `kind`: `single` (одиночный прогон), "
                     "`experiment` и его `experiment_item` по документам, "
                     "`study` (факторный перебор), `calibration`, `ingest` и "
                     "`ingest_item`. Элементы связаны с родителем через "
                     "`parent_id` — фильтруйте по нему, чтобы получить "
                     "состав эксперимента или исследования.",
         response_description="Общее число прогонов под фильтром и "
                              "запрошенная страница",
         responses={**COMMON_RESPONSES})
def list_runs(
    kind: Optional[str] = Query(
        default=None,
        description="вид прогона: single, experiment, experiment_item, study, "
                    "calibration, ingest, ingest_item"),
    status: Optional[str] = Query(
        default=None,
        description="статус: pending, running, done, error, cancelled, interrupted"),
    parent_id: Optional[int] = Query(
        default=None, description="только дочерние прогоны указанного родителя"),
    limit: int = Query(default=50, ge=1, le=500, description="размер страницы"),
    offset: int = Query(default=0, ge=0, description="сдвиг от начала списка"),
) -> RunList:
    with _db() as db:
        total, rows = db.list_runs(
            kind=kind, status=status, parent_id=parent_id,
            limit=limit, offset=offset)
    return RunList(total=total, items=[run_row_to_info(r) for r in rows])


@app.get("/api/history/versions", include_in_schema=False)
def history_versions(kind: Optional[str] = None, status: Optional[str] = None,
                     page: int = Query(1, ge=1, le=2147483647)):
    with _db() as db:
        page_size = 20
        rows = db.history_index(kind, status, page, page_size)
    total = rows[0]["group_count"] if rows else 0
    return {"items": rows, "pages": (total + page_size - 1) // page_size}


@app.get("/api/runs/{run_id}", response_model=RunInfo, tags=["runs"],
         summary="Состояние и результат прогона",
         description="**Метод опроса для всех фоновых операций.** Вызывайте "
                     "его каждые 2–5 секунд, пока `status` не станет `done`, "
                     "`error` или `cancelled`.\n\n"
                     "Жизненный цикл: `pending` → `running` → "
                     "`done` | `error` | `cancelled`; отдельный статус "
                     "`interrupted` означает, что задача не пережила "
                     "перезапуск процесса (для исследований есть "
                     "возобновление).\n\n"
                     "Пока задача идёт, текущий шаг виден в `progress`; по "
                     "завершении итог лежит в `result` — реферат, класс, Q, "
                     "z, тайминги и траектория итераций.",
         response_description="Полная карточка прогона: вид, статус, "
                              "конфигурация, прогресс, результат и тайминги",
         responses={**COMMON_RESPONSES, **ERR_404})
def get_run(run_id: RunIdPath) -> RunInfo:
    with _db() as db:
        row = db.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Прогон {run_id} не найден")
    return RunInfo(**run_row_to_info(row))


@app.post("/api/runs", response_model=RunAccepted, status_code=202,
          tags=["runs"],
          summary="Одиночный прогон сквозного сценария (в фоне)",
          response_description="Прогон принят в работу: возвращён `run_id` "
                               "для опроса `GET /api/runs/{run_id}`. "
                               "Результата в этом ответе НЕТ.",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_422})
def create_run(request: RunRequest,
               background_tasks: BackgroundTasks) -> RunAccepted:
    """**Главная операция интеграции**: один документ → реферат с оценкой.

    Метод асинхронный: он лишь создаёт запись в `portal_runs` со статусом
    `pending`, ставит фоновую задачу и сразу отвечает `202` с `run_id`.
    Реферат забирается опросом `GET /api/runs/{run_id}`.

    **Что подать на вход.** Либо `text` (тогда портал заведёт новую
    публикацию с `source='portal'`), либо `publication_id` уже имеющейся в
    корпусе. Публикация проверяется до принятия — несуществующий id
    отклоняется сразу `404`, а не ошибкой в фоне.

    **Конфигурация** (`config`) задаёт режим: три бинарных флага
    (`use_keywords`, `use_feedback`, `revise`), модель и бэкенд, стартовые
    параметры генерации `theta0`, предел итераций `t_max`, источник терминов
    и `profile_id` калибровочного профиля TSM. Для `lang=ru` профиль
    обязателен; при `lang=en` генерация однопроходная и без диагноза.

    **Что произойдёт дальше.** Портал очистит текст, вызовет KWE за
    терминами (если `use_keywords`), передаст их в KGS, тот в цикле сходит в
    TSM за диагнозом и вернёт лучший реферат; результат ляжет в БД и в поле
    `result` прогона.
    """
    with _db() as db:
        return _schedule_single_run(db, request, background_tasks)


def _schedule_single_run(db, request: RunRequest, background_tasks: BackgroundTasks) -> RunAccepted:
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


@app.get("/api/user/config", response_model=UserConfiguration, tags=["runs"],
         summary="Получить опубликованную конфигурацию для пользователя",
         responses=COMMON_RESPONSES)
def get_user_config() -> UserConfiguration:
    with _db() as db:
        row = db.get_user_config()
    return UserConfiguration(**row) if row else UserConfiguration()


@app.put("/api/user/config", response_model=UserConfiguration, tags=["runs"],
         summary="Опубликовать конфигурацию для пользователя",
         responses={**COMMON_RESPONSES, **ERR_422})
def put_user_config(config: RunConfig) -> UserConfiguration:
    if config.theta0 and config.theta0.target_words is not None and config.theta0.target_words < 50:
        raise HTTPException(422, "Целевая длина должна быть не меньше 50 слов")
    if config.lang == "ru" and config.use_keywords and not (settings.kwe_url or settings.kwe_dummy):
        raise HTTPException(422, "Для конфигурации с ключевыми словами подключите KWE")
    with _db() as db:
        row = db.save_user_config(config.model_dump(mode="json"))
    return UserConfiguration(**row)


@app.post("/api/user/runs", response_model=RunAccepted, status_code=202, tags=["runs"],
          summary="Запустить реферирование с опубликованной конфигурацией",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_409, **ERR_422})
def create_user_run(request: UserRunRequest, background_tasks: BackgroundTasks) -> RunAccepted:
    with _db() as db:
        row = db.get_user_config()
        if row is None:
            raise HTTPException(409, "Разработчик ещё не опубликовал конфигурацию для пользователя")
        run = request.resolve(RunConfig.model_validate(row["config"]))
        return _schedule_single_run(db, run, background_tasks)


@app.post("/api/runs/{run_id}/cancel", response_model=RunAccepted,
          tags=["runs"],
          summary="Мягкая отмена прогона (на границе шага/документа)",
          description="Отмена **мягкая**: статус выставляется сразу, но "
                      "текущий HTTP-вызов к соседу не прерывается — задача "
                      "остановится на ближайшей границе шага (а для "
                      "пакетных работ — на границе документа). Уже "
                      "записанные результаты остаются в БД.",
          response_description="Отмена принята; прогон перейдёт в статус "
                               "`cancelled` на ближайшей границе шага",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_409})
def cancel_run(run_id: RunIdPath) -> RunAccepted:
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

def _series_revisions(configs, pub_ids):
    """Pin each applicable profile once, before scheduling any document."""
    wanted = {c["profile_id"] for c in configs if c.get("lang", "ru") == "ru"}
    if not wanted or settings.tsm_dummy:
        return {}
    revisions = {}
    for p in tsm_client.profiles():
        pid = p["profile_id"]
        if pid not in wanted or not p.get("profile_revision"):
            continue
        if p.get("test_ids") is not None and not set(pub_ids).issubset(p["test_ids"]):
            raise HTTPException(422, f"{pid}: в серию входят документы вне зафиксированного теста")
        revisions[pid] = p["profile_revision"]
    if revisions.keys() != wanted:
        raise HTTPException(422, "Не найдены все ревизии для серии")
    if any(c.get("expected_revision") and revisions.get(c["profile_id"]) != c["expected_revision"]
           for c in configs):
        raise HTTPException(409, "Запрошенная ревизия не соответствует профилю")
    return revisions


@app.post("/api/experiments", response_model=RunAccepted, status_code=202,
          tags=["experiments"],
          summary="Пакетный запуск конфигурации над выборкой (в фоне)",
          response_description="Эксперимент принят: возвращён `run_id` для "
                               "опроса `GET /api/experiments/{run_id}`",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_422})
def create_experiment(request: ExperimentRequest,
                      background_tasks: BackgroundTasks) -> RunAccepted:
    """Одна конфигурация, много документов: массовое реферирование.

    Отличие от `POST /api/runs` — не один документ, а подвыборка корпуса,
    заданная фильтром `source`/`tag`/`limit` либо явным списком `ids`.
    Документы обрабатываются последовательно, каждый становится отдельным
    прогоном `experiment_item` с `parent_id` эксперимента.

    Выборка резолвится сразу: пустая отклоняется `400`, а не падает в фоне.
    Строка эксперимента хранит и конфигурацию, и состав выборки — прогон
    впоследствии воспроизводим. Прогресс и элементы — в
    `GET /api/experiments/{id}`, сводная таблица — в `…/export.csv`.
    """
    with _db() as db:
        pub_ids = resolve_selection(db, request.selection)
        if not pub_ids:
            raise HTTPException(
                status_code=400,
                detail="Подвыборка корпуса пуста — уточните source/tag/limit/ids")
        pins = _series_revisions([request.config.model_dump()], pub_ids)
        if pins:
            request.config.expected_revision = pins[request.config.profile_id]
        request.selection.ids = pub_ids
        exp_id = db.create_run(
            "experiment",
            config=wrap_experiment_config(request.config, request.selection))
    background_tasks.add_task(
        run_experiment_task, exp_id,
        request.config.model_dump(mode="json"), pub_ids)
    return RunAccepted(run_id=exp_id)


@app.get("/api/experiments/{experiment_id}", response_model=ExperimentDetail,
         tags=["experiments"], summary="Эксперимент и его элементы по документам",
         description="Карточка эксперимента вместе со всеми прогонами по "
                     "документам. Опрашивайте, пока статус эксперимента не "
                     "станет терминальным; по элементам видно, на каком "
                     "документе работа сейчас.",
         response_description="Эксперимент и список его элементов "
                              "(по одному на документ выборки)",
         responses={**COMMON_RESPONSES, **ERR_404})
def get_experiment(experiment_id: ExperimentIdPath) -> ExperimentDetail:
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
         summary="Выгрузка результатов эксперимента в CSV (§8)",
         description="Строка = документ, колонки = конфигурация и результат "
                     "(класс, Q, z, число итераций, причина останова, "
                     "тайминги). Файл отдаётся как вложение.",
         response_description="CSV-файл с результатами по всем документам "
                              "эксперимента",
         response_class=Response,
         responses={200: {"content": {"text/csv": {}},
                          "description": "CSV-файл во вложении"},
                    **COMMON_RESPONSES, **ERR_404})
def export_experiment(experiment_id: ExperimentIdPath) -> Response:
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
          summary="Факторный перебор конфигураций над выборкой (§9)",
          response_description="Исследование принято: возвращён `run_id` для "
                               "опроса `GET /api/studies/{run_id}`",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_422})
def create_study(request: StudyRequest,
                 background_tasks: BackgroundTasks) -> RunAccepted:
    """Много конфигураций × много документов: сравнение вариантов.

    Дизайн задаётся осями (модели, режимы, методы извлечения, профили,
    контекстное окно…); их декартово произведение даёт сетку конфигураций,
    каждая исполняется как отдельный эксперимент над одной и той же
    выборкой. Иерархия прогонов: `study` → `experiment` → `experiment_item`.

    Размер сетки можно узнать заранее: `POST /api/studies/preview` (БД не
    нужна). Пустая выборка или пустая сетка отклоняются `400`.

    Исследование самодостаточно для воспроизведения: строка хранит дизайн,
    точные идентификаторы документов, версию портала и снимок доступности
    сервисов на момент запуска. Прерванный перебор возобновляется
    идемпотентно — `POST /api/studies/{id}/resume`.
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
        base = request.base.model_dump(mode="json")
        base["_profile_revisions"] = _series_revisions(grid, pub_ids)
        for cfg in grid:
            if cfg.get("profile_id") in base["_profile_revisions"]:
                cfg["expected_revision"] = base["_profile_revisions"][cfg["profile_id"]]
        request.selection.ids = pub_ids
        provenance = {
            "planned_configs": grid,
            "base": base,
            "design": factors,
            "selection": request.selection.model_dump(mode="json"),
            "grid_size": len(grid),
            "portal_version": VERSION,
            "services": check_services(settings),
        }
        study_id = db.create_run("study", config=provenance)
    background_tasks.add_task(
        run_study_task, study_id,
        base, factors, pub_ids)
    return RunAccepted(run_id=study_id)


@app.post("/api/studies/preview", tags=["studies"],
          summary="Реальный размер сетки конфигураций (после дедупликации осей)",
          response_description="Число уникальных конфигураций, которые даст "
                               "этот дизайн (`grid_size`)",
          responses={**ERR_422})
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
         summary="Исследование, его конфигурации и сводка модель×режим",
         description="Карточка исследования вместе со списком экспериментов "
                     "(по одному на конфигурацию сетки). Сводка считается "
                     "на лету, пока перебор идёт, и фиксируется в `result` "
                     "по завершении — прогресс виден в реальном времени.",
         response_description="Исследование со сводкой и список его "
                              "экспериментов-конфигураций",
         responses={**COMMON_RESPONSES, **ERR_404})
def get_study(study_id: StudyIdPath) -> StudyDetail:
    with _db() as db:
        row = db.get_run(study_id)
        if row is None or row["kind"] != "study":
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        _, exps = db.list_runs(kind="experiment", parent_id=study_id, limit=100_000)
        # Живая сводка (пока идёт) — в result попадёт финальная.
        # Read-only projection for historical rows and resumed studies.
        if (row.get("result") or {}).get("summary_version") != 2 or row["status"] == "running":
            summary = study_summary(db, study_id)
            row = {**row, "result": {**(row.get("result") or {}), **summary}}
    return StudyDetail(
        study=RunInfo(**run_row_to_info(row)),
        experiments=[RunInfo(**run_row_to_info(e)) for e in reversed(exps)])


@app.get("/api/studies/{study_id}/export.csv", tags=["studies"],
         summary="Сводная таблица модель×режим в CSV (§9)",
         description="Агрегаты по конфигурациям: средняя Q, доля попаданий в "
                     "целевой класс c1, отклонения по осям, число итераций. "
                     "Детализация по документам лежит в `items.csv` каталога "
                     "исследования на диске.",
         response_description="CSV-файл со сводкой по конфигурациям",
         response_class=Response,
         responses={200: {"content": {"text/csv": {}},
                          "description": "CSV-файл во вложении"},
                    **COMMON_RESPONSES, **ERR_404})
def export_study(study_id: StudyIdPath) -> Response:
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
         summary="Провенанс исследования: что, чем, над чем и что вышло (§9)",
         response_description="JSON-файл с полной записью прогона: дизайн, "
                              "выборка, версии, статусы, тайминги и карта "
                              "выходных файлов",
         response_class=Response,
         responses={200: {"content": {"application/json": {}},
                          "description": "JSON-файл во вложении"},
                    **COMMON_RESPONSES, **ERR_404})
def export_study_provenance(study_id: StudyIdPath) -> Response:
    """Скачать полную запись исследования одним JSON.

    Содержит **что** запускали (дизайн осей, база конфигурации, размер
    сетки), **чем** (версия портала, снимок доступности сервисов), **над
    чем** (выборка и точные идентификаторы документов — фильтр со временем
    даст другой набор, поэтому фиксируются сами id), **что вышло** (статусы,
    тайминги, агрегаты) и **где какой файл**.

    Тот же файл кладётся в `results/study_<id>/provenance.json`; эндпоинт
    нужен, когда до файловой системы портала доступа нет. Доступен и для
    сбойного исследования — там он нужнее всего.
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
          summary="Перезаписать сводные таблицы исследования на диск (§8)",
          response_description="Карта записанных файлов: имя таблицы → путь "
                               "в каталоге исследования",
          responses={**COMMON_RESPONSES, **ERR_404})
def write_study_tables_now(study_id: StudyIdPath) -> dict:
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
          summary="Возобновить исследование (пропустить уже посчитанное, §9)",
          response_description="Возобновление принято: тот же `run_id`, "
                               "перебор продолжится с недоделанных ячеек",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_404})
def resume_study(study_id: StudyIdPath,
                 background_tasks: BackgroundTasks) -> RunAccepted:
    """Продолжить прерванный перебор, ничего не пересчитывая заново.

    Дизайн и выборка берутся из сохранённого провенанса, поэтому набор
    документов гарантированно тот же. Завершённые конфигурации и документы
    пропускаются (идемпотентность по ячейке сетки), недоделанные —
    досчитываются. Безопасно вызывать повторно.
    """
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
          summary="Запуск калибровки профиля через TSM /calibrate (в фоне)",
          response_description="Калибровка принята: возвращён `run_id` для "
                               "опроса `GET /api/runs/{run_id}`",
          responses={**COMMON_RESPONSES, **ERR_422})
def create_calibration(request: CalibrationRequest,
                       background_tasks: BackgroundTasks) -> RunAccepted:
    """Построить калибровочный профиль — эталон, без которого нет оценки.

    Профиль снимает распределение базовых метрик по парам «оригинал —
    авторский реферат» из корпуса; именно относительно него считаются
    z-отклонения, классы и Q. Пока в системе нет ни одного профиля,
    диагностические прогоны запускать нельзя.

    Портал сам не калибрует: параметры передаются в TSM `/calibrate` как есть
    (владелец контракта — TSM). Вызов очень долгий — по корпусу в сотни
    документов это минуты на GPU и часы на CPU, — поэтому исполняется в
    фоне. Статус и итог — `GET /api/runs/{id}`; готовый профиль появится в
    `GET /api/profiles`.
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
         summary="Счётчики по таблицам общей БД",
         description="Сводка по наполнению базы: публикации по источникам, "
                     "термины по методам, рефераты по типам, метрики и "
                     "прогоны по видам и статусам. Дешёвый способ понять, "
                     "что вообще есть в системе.",
         response_description="Счётчики по каждой таблице и её разрезам",
         responses={**COMMON_RESPONSES})
def data_overview(include_coverage: bool = False) -> DataOverview:
    with _db() as db:
        return DataOverview(**db.overview(include_coverage=include_coverage))


@app.post("/api/data/runs/export.csv", tags=["data"],
          summary="Выгрузка выделенных прогонов в CSV",
          description="Произвольный набор прогонов по списку идентификаторов "
                      "— в отличие от выгрузки эксперимента, ограниченной "
                      "одним родителем. Метод POST, потому что список id "
                      "может быть длинным.",
          response_description="CSV-файл с выбранными прогонами",
          response_class=Response,
          responses={200: {"content": {"text/csv": {}},
                           "description": "CSV-файл во вложении"},
                     **COMMON_RESPONSES, **ERR_404})
def export_runs(request: RunsSelection) -> Response:
    with _db() as db:
        rows = db.list_runs_by_ids(request.run_ids)
    if not rows:
        raise HTTPException(status_code=404, detail="Прогоны не найдены")
    return Response(
        content=runs_export_csv(rows), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="runs.csv"'})


@app.post("/api/data/runs/delete", response_model=DeletePreview, tags=["data"],
          summary="Удалить выделенные прогоны (по умолчанию — предпросмотр)",
          response_description="Сколько объектов затронет операция (при "
                               "`dry_run=true`) или сколько удалено",
          responses={**COMMON_RESPONSES, **ERR_404})
def delete_runs(request: RunsDeleteRequest) -> DeletePreview:
    """Уборка истории. **По умолчанию ничего не удаляет.**

    `dry_run=true` (значение по умолчанию) — только подсчёт: выбор одного
    исследования тянет за собой сотни элементов, и это надо увидеть заранее.
    Для фактического удаления передайте `dry_run=false`.

    Потомки уходят каскадом: `study` → `experiment` → `experiment_item`.
    Машинные рефераты и их метрики удаляются лишь при `with_results=true`;
    авторские рефераты и записи корпуса недостижимы для удаления — это
    ограничение зашито в SQL, а не в проверку на уровне API.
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
          summary="Удалить публикации портала (корпус защищён)",
          response_description="Сколько публикаций затронет операция и "
                               "сколько защищено от удаления (`protected`)",
          responses={**COMMON_RESPONSES})
def delete_publications(request: PublicationsDeleteRequest) -> DeletePreview:
    """Удаление только тех публикаций, которые создал портал (`source='portal'`).

    Записи исследовательского корпуса пропускаются и возвращаются счётчиком
    `protected` — ограничение зашито в SQL, обойти его через API невозможно.
    Термины, рефераты и метрики удаляемых публикаций уходят каскадом.
    Как и для прогонов, по умолчанию действует режим предпросмотра
    `dry_run=true`.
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


@app.get("/api/data/publication-filters", response_model=CatalogFilters, tags=["data"],
         summary="Корпуса и теги для фильтров каталога",
         responses={**COMMON_RESPONSES})
def publication_catalog_filters() -> CatalogFilters:
    with _db() as db:
        return CatalogFilters(**db.publication_catalog_filters())


@app.get("/api/data/publications", response_model=PublicationCatalog, tags=["data"],
         summary="Каталог документов с поиском по заголовку или ID",
         responses={**COMMON_RESPONSES})
def publication_catalog(
    q: str = Query(default="", max_length=300),
    source: Optional[str] = None,
    tag: Optional[str] = None,
    has_abstracts: Optional[bool] = None,
    sort: Literal["newest", "title"] = "newest",
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PublicationCatalog:
    with _db() as db:
        return PublicationCatalog(**db.publication_catalog(
            q.strip(), source, tag, has_abstracts, sort, limit, offset))


@app.get("/api/data/publications/{publication_id}/text",
         response_model=PublicationText, tags=["data"],
         summary="Исходный текст публикации для просмотра прогона",
         responses={**COMMON_RESPONSES, **ERR_404})
def publication_text(publication_id: int) -> PublicationText:
    with _db() as db:
        pub = db.get_publication(publication_id)
    if pub is None:
        raise HTTPException(404, f"Публикация {publication_id} не найдена")
    return PublicationText(title=pub["title"], text=pub["full_text"] or pub["clean_text"] or "")


@app.get("/api/data/publications/{publication_id}",
         response_model=PublicationDetail, tags=["data"],
         summary="Карточка документа: тексты, термины, рефераты, метрики",
         response_description="Полная карточка публикации с усечёнными "
                              "списками; полные количества — в полях "
                              "`*_total`",
         responses={**COMMON_RESPONSES, **ERR_404})
def publication_detail(
    publication_id: int,
    abstracts_limit: int = Query(
        default=20, ge=1, le=200,
        description="сколько рефератов показать (свежие сверху)"),
    keywords_per_method: int = Query(
        default=50, ge=1, le=500,
        description="сколько извлечённых терминов на метод (топ по весу)"),
    abstracts_offset: int = Query(default=0, ge=0),
    include_runs: bool = False,
) -> PublicationDetail:
    """Карточка документа с ограничениями (полные числа — в полях *_total).

    Документ корпуса накапливает результаты всех прогонов; без лимитов ответ
    достигал мегабайтов, а страница — десятков тысяч узлов DOM.
    """
    with _db() as db:
        card = db.publication_card(publication_id, abstracts_limit,
                                   keywords_per_method, abstracts_offset, include_runs)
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
            "aspect": a.get("aspect"), "run_id": a.get("run_id"),
            "q": a.get("q"), "diagnostic_class": a.get("diagnostic_class"),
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
          summary="Предпросмотр загрузки: разобрать присланные PDF (в БД не пишет)",
          response_description="Партия принята: возвращён `run_id` для опроса "
                               "`GET /api/data/ingest/{run_id}`",
          responses={**COMMON_RESPONSES, **ERR_422,
                     413: {"model": ErrorResponse,
                           "description": "Превышен лимит на число файлов "
                                          "или размер каждого из них"}})
async def ingest_preview_upload(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="PDF-файлы"),
    with_tables: bool = Form(True),
) -> RunAccepted:
    """**Шаг 1 из 2** пополнения корпуса: разбор PDF без записи в БД.

    Файлы (multipart) сохраняются в стейджинг и разбираются в фоне: из
    каждого PDF извлекается текстовый слой, таблицы сохраняются инлайн-
    разметкой Markdown (`with_tables`), отрезаются список литературы и
    колонтитулы. Сканы без текстового слоя отбраковываются по длине текста
    (OCR не выполняется).

    **В корпус ничего не пишется.** Результат разбора — манифест, который
    можно просмотреть и поправить, после чего зафиксировать шагом 2
    (`POST /api/data/ingest/{run_id}/commit`).
    """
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
          summary="Предпросмотр загрузки: разобрать PDF из каталога на сервере",
          response_description="Партия принята: возвращён `run_id` для опроса "
                               "`GET /api/data/ingest/{run_id}`",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_404,
                     403: {"model": ErrorResponse,
                           "description": "Режим каталога выключен: не задан "
                                          "`PORTAL_INGEST_ALLOWED_ROOT`"}})
def ingest_preview_scan(request: IngestScanRequest,
                        background_tasks: BackgroundTasks) -> RunAccepted:
    """То же, что загрузка файлов, но источник — каталог на сервере портала.

    Удобно для массового пополнения: файлы не гоняются по HTTP. Из
    соображений безопасности сканируется **только** поддерево разрешённого
    корня `PORTAL_INGEST_ALLOWED_ROOT`; путь вне него отклоняется `400`, а
    незаданный корень означает, что режим выключен целиком (`403`).
    """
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
         tags=["ingest"],
         summary="Партия загрузки: манифест разбора + записанные документы",
         description="Опрашивайте после запуска предпросмотра. По завершении "
                     "в `result.manifest` лежит список разобранных "
                     "документов: заголовок, длина текста, признак дубля по "
                     "`content_hash`, признак скана и число проблемных "
                     "символов. Это то, что нужно показать оператору перед "
                     "фиксацией.",
         response_description="Карточка партии с манифестом разбора и "
                              "элементами по документам",
         responses={**COMMON_RESPONSES, **ERR_404})
def get_ingest(run_id: IngestIdPath) -> IngestDetail:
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
         summary="Полный очищенный текст документа партии (для предпросмотра/правки)",
         response_description="Текст документа ровно в том виде, в каком он "
                              "ляжет в `clean_text`, плюс имя файла, "
                              "заголовок и число проблемных символов",
         responses={**COMMON_RESPONSES, **ERR_404})
def ingest_item_text(run_id: IngestIdPath, idx: IngestIdxPath):
    """Текст одного разобранного документа из стейджинга.

    Манифест партии содержит только сводку; полный текст берётся отсюда —
    чтобы показать его оператору и дать поправить перед записью в корпус.
    Правленый текст передаётся обратно в шаге фиксации.
    """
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
          summary="Подтвердить загрузку выбранных документов в корпус",
          response_description="Фиксация принята: возвращён тот же `run_id`, "
                               "итог записи — в его `result`",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_409, **ERR_422})
def commit_ingest(run_id: IngestIdPath, request: IngestCommitRequest,
                  background_tasks: BackgroundTasks) -> RunAccepted:
    """**Шаг 2 из 2**: записать отобранные документы партии в `publications`.

    В `items` передаётся решение по каждому документу манифеста: брать или
    нет (`include`), с каким заголовком и — при необходимости — с
    исправленным текстом. Обязательное поле `source` даёт имя набору, под
    которым документы лягут в корпус.

    Дубликаты отсекаются по хэшу содержимого (`content_hash`), поэтому
    повторная загрузка тех же PDF безопасна. Вызов до готовности
    предпросмотра отклоняется `409`.
    """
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
          summary="Предпросмотр объёма выборки без записи в БД",
          response_description="Человекочитаемый источник выборки, размер "
                               "доступного пула и состав будущей выборки",
          responses={**COMMON_RESPONSES, **ERR_422})
def preview_expert_sample(request: ExpertStudyRequest):
    """Сколько позиций даст текущий дизайн и хватит ли материала в корпусе.

    Ничего не создаёт — только считает. Полезно, чтобы подобрать размеры
    частей выборки до того, как заводить исследование и рассылать анкеты.
    """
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
          summary="Создать исследование: отобрать выборку и завести экспертов",
          response_description="Созданное исследование: состав выборки и "
                               "коды заведённых экспертов",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_422})
def create_expert_study(request: ExpertStudyRequest) -> ExpertStudyDetail:
    """Отобрать материал для слепой экспертной оценки метрики.

    Два формата (`kind`): **`rating`** — эксперт оценивает каждый реферат по
    критериям 1–5 и отмечает недостатки; **`ranking`** — эксперт
    упорядочивает несколько рефератов одного документа от лучшего к худшему.

    Выборка формата `rating` состоит из трёх частей: случайное **ядро** (на
    нём считаются корреляции), **добор редких классов** и **якоря**
    (авторские и предельные машинные рефераты). Режим `full` берёт весь пул
    целиком без сэмплирования.

    Отбор детерминирован `seed`: тот же дизайн даёт ту же выборку. Каждое
    исследование независимо — своя выборка, свои параметры и своя группа
    экспертов, так что можно провести пилот, а затем основной опрос.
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
         summary="Список экспертных исследований",
         description="Не путать с факторными исследованиями `/api/studies` — "
                     "у экспертных свой жизненный цикл "
                     "(`draft` → `open` → `closed`) и своя таблица.",
         response_description="Карточки исследований со счётчиками позиций, "
                              "экспертов и собранных оценок",
         responses={**COMMON_RESPONSES})
def list_expert_studies(limit: int = Query(default=100, ge=1, le=500)):
    with _db() as db:
        rows = db.list_expert_studies(limit=limit)
    return {"items": [_study_info(r) for r in rows]}


@app.get("/api/expert-studies/{study_id}", response_model=ExpertStudyDetail,
         tags=["expert"], summary="Исследование: дизайн, выборка, эксперты",
         description="Состояние сбора ответов: по каждому эксперту видно, "
                     "сколько позиций он уже оценил из общего числа.",
         response_description="Карточка исследования, состав выборки и "
                              "прогресс каждого эксперта",
         responses={**COMMON_RESPONSES, **ERR_404})
def get_expert_study(study_id: ExpertStudyIdPath) -> ExpertStudyDetail:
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
         summary="Позиции для оценивания (анонимно, в порядке эксперта)",
         response_description="Позиции в индивидуальном порядке эксперта: "
                              "тексты и его собственные ранее сохранённые "
                              "ответы",
         responses={**COMMON_RESPONSES, **ERR_404})
def expert_worklist(study_id: ExpertStudyIdPath, expert: str = Query(...)):
    """Рабочий список одного эксперта — **слепой**.

    В выдачу не попадают ни модель, ни метод извлечения, ни класс, ни
    автоматическая оценка Q: иначе экспертное суждение перестанет быть
    независимым, а вся валидация метрики потеряет смысл. У каждого эксперта
    свой порядок предъявления позиций.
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
          summary="Сохранить оценку позиции (по мере заполнения)",
          description="Оценки сохраняются по одной, по мере заполнения — "
                      "эксперт может прерваться и вернуться. Повторная "
                      "отправка той же позиции перезаписывает ответ. "
                      "Закрытое исследование правок не принимает (`409`).",
          response_description="Оценка сохранена",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_409, **ERR_422})
def save_expert_rating(study_id: ExpertStudyIdPath, request: ExpertRatingRequest):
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
          summary="Сохранить упорядочение набора (ranking)",
          response_description="Упорядочение сохранено",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_409, **ERR_422})
def save_expert_ranking(study_id: ExpertStudyIdPath, request: ExpertRankingRequest):
    """Аналог сохранения оценки для формата `ranking`.

    Записываются ранги кандидатов одного документа: 1 — лучший реферат,
    ничьи допускаются. Как и оценки, сохраняются по мере заполнения и
    перезаписываются при повторной отправке.
    """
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
         summary="Все оценки с диагнозом — вход для анализа",
         response_description="Сырые оценки всех экспертов по всем позициям "
                              "вместе с автоматическим диагнозом",
         responses={**COMMON_RESPONSES, **ERR_404})
def get_expert_ratings(study_id: ExpertStudyIdPath):
    """Сырые данные для статистики (согласие экспертов, корреляции с Q).

    Считать коэффициенты здесь portal не будет — это математика оценки, её
    место в TSM; отсюда данные уходят на анализ. Метод полезен и сам по
    себе, если статистику хочется посчитать своими средствами.
    """
    with _db() as db:
        if db.get_expert_study(study_id) is None:
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
        rows = db.expert_ratings(study_id)
    return {"study_id": study_id, "ratings": rows}


@app.get("/api/expert-studies/{study_id}/questionnaire.md", tags=["expert"],
         summary="Анкета эксперта в Markdown (работа без приложения)",
         description="Выгружает рабочий список эксперта обычным "
                     "Markdown-файлом: его можно прочитать где угодно, "
                     "заполнить в любом редакторе и вернуть через "
                     "`POST …/import` — ответы разберутся автоматически.\n\n"
                     "Формат рассчитан и на человека, и на машину: оценки — "
                     "обычная таблица, недостатки — чек-боксы `- [x]`, а "
                     "привязка к позициям и эксперту — невидимые "
                     "HTML-комментарии. Анкета слепая, как и веб-выдача.",
         response_description="Markdown-файл анкеты во вложении",
         response_class=Response,
         responses={200: {"content": {"text/markdown": {}},
                          "description": "Markdown-файл во вложении"},
                    **COMMON_RESPONSES, **ERR_404})
def expert_questionnaire(
    study_id: ExpertStudyIdPath,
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
          summary="Загрузить заполненную анкету (Markdown)",
          response_description="Сколько позиций найдено в файле и сколько "
                               "ответов записано",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_409, **ERR_422})
def import_expert_questionnaire(study_id: ExpertStudyIdPath, request: QuestionnaireImport):
    """Разобрать заполненный файл анкеты и записать ответы.

    Вид анкеты (оценка или ранжирование) определяется по служебной метке в
    файле. Исследование и эксперт тоже берутся из меток: несовпадение с
    адресом запроса — ошибка, иначе ответы легко уехали бы не туда.
    Файл без единой распознанной позиции отклоняется `422`.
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
          summary="Анализ результатов: согласие экспертов и корреляции (считает TSM)",
          response_description="Три таблицы § 4.3.4: согласие экспертов, "
                               "согласованность метрик с их суждением и "
                               "«класс × названный недостаток», плюс точки "
                               "для диаграммы рассеяния",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_404})
def analyze_expert_study(
    study_id: ExpertStudyIdPath,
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
          summary="Записать таблицы 4.x.1–4.x.3 и точки рисунка в results/",
          response_description="Карта записанных файлов: имя таблицы → путь "
                               "в каталоге исследования",
          responses={**COMMON_RESPONSES, **ERR_400, **ERR_404})
def write_expert_tables(
    study_id: ExpertStudyIdPath,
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
         summary="Выгрузка таблицы анализа в CSV",
         description="Одна из четырёх таблиц анализа на выбор "
                     "(`table`): согласованность метрик, согласие экспертов, "
                     "разбор недостатков по классам или точки диаграммы "
                     "рассеяния «экспертная оценка × Q».",
         response_description="CSV-файл выбранной таблицы анализа",
         response_class=Response,
         responses={200: {"content": {"text/csv": {}},
                          "description": "CSV-файл во вложении"},
                    **COMMON_RESPONSES, **ERR_400, **ERR_404, **ERR_422})
def export_expert_study(
    study_id: ExpertStudyIdPath,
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
            summary="Удалить исследование вместе с выборкой и оценками",
            response_description="Исследование удалено; возвращён его "
                                 "идентификатор",
            responses={**COMMON_RESPONSES, **ERR_404})
def delete_expert_study(study_id: ExpertStudyIdPath):
    """Каскадно удаляет позиции, экспертов и их оценки (например, пилот).

    Рефераты и публикации не трогаются — исследование лишь ссылается на них.
    """
    with _db() as db:
        if not db.delete_expert_study(study_id):
            raise HTTPException(status_code=404,
                                detail=f"Исследование {study_id} не найдено")
    return {"deleted": study_id}


@app.post("/api/expert-studies/{study_id}/status", tags=["expert"],
          summary="Открыть или закрыть исследование",
          description="Жизненный цикл: `draft` → `open` (идёт сбор ответов) → "
                      "`closed` (правки не принимаются). Закрытое "
                      "исследование можно переоткрыть для добора ответов.",
          response_description="Новый статус исследования",
          responses={**COMMON_RESPONSES, **ERR_404, **ERR_422})
def set_expert_study_status(study_id: ExpertStudyIdPath, status: str = Query(...)):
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
         summary="Методы извлечения KWE (прокси GET /methods)",
         description="Справочник допустимых значений `config.terms.method` "
                     "при запуске прогона. Недоступные методы приходят в "
                     "списке с причиной недоступности.",
         response_description="Ответ KWE как есть: перечень методов с "
                              "параметрами и метод по умолчанию",
         responses={**COMMON_RESPONSES})
def kwe_methods():
    return kwe_client.methods()


@app.post("/api/isolated/{operation}", tags=["reference"],
          summary="Изолированные опыты KGS без записи в базу прогонов")
def isolated(operation: Literal["compare", "json", "validate"], payload: dict):
    if settings.kgs_dummy:
        raise HTTPException(503, "Требуется сервис KGS. Отключите PORTAL_KGS_DUMMY для этих опытов.")
    # Only public task data can cross the boundary to KGS.
    allowed = {"backend", "model", "budget", "selection_strategy", "seed", "repeat"}
    tasks = []
    if operation == "compare":
        allowed.update(("original_text", "profile_id", "expected_encoder", "expected_revision", "target_words"))
    elif operation == "json":
        allowed.add("task")
        tasks = [payload.get("task")]
    else:
        options = payload.get("options", {})
        if not isinstance(options, dict) or options.keys() - allowed:
            raise HTTPException(422, "Недопустимые параметры серии")
        allowed = {"tasks", "options"}
        tasks = payload.get("tasks")
    public = {"id", "description", "instruction", "parameters"}
    if (payload.keys() - allowed or not isinstance(tasks, list) or len(tasks) > 50
            or any(not isinstance(t, dict) or t.keys() != public for t in tasks)):
        raise HTTPException(422, "Проверьте поля запроса. Для JSON разрешены только открытые задания.")
    return kgs_client.isolated(operation, payload)


@app.get("/api/kgs/models", tags=["reference"],
         summary="Модели генерации KGS (прокси GET /models)",
         description="Справочник допустимых значений `config.model`. Список "
                     "зависит от бэкенда: для `ollama` это скачанные веса, "
                     "для `openrouter` — курируемый перечень облачных "
                     "моделей.",
         response_description="Ответ KGS как есть: модели бэкенда и модель "
                              "по умолчанию",
         responses={**COMMON_RESPONSES})
def kgs_models(backend: Optional[str] = Query(default=None)):
    return kgs_client.models(backend)


@app.get("/api/kgs/deps", tags=["reference"],
         summary="Бэкенды генерации и доступность соседей KGS (прокси GET /deps)",
         response_description="Ответ KGS как есть: перечень бэкендов, бэкенд "
                              "по умолчанию и доступность TSM/KWE со стороны KGS",
         responses={**COMMON_RESPONSES})
def kgs_deps():
    """Справочник допустимых значений `config.backend`.

    Перечень бэкендов (`transformers` | `ollama` | `openrouter` | `dummy`)
    нужен для осей «бэкенд · модель» факторного перебора и для выбора
    бэкенда в консоли."""
    return kgs_client.deps()


@app.get("/api/kgs/registries", tags=["reference"],
         summary="Реестры инструкций ι и форматов f KGS",
         description="Справочник допустимых значений `config.theta0.instruction` "
                     "и `config.theta0.fmt` — инструкция для модели и формат "
                     "подачи ключевых терминов в промпт.",
         response_description="Ответ KGS как есть: идентификаторы инструкций "
                              "и форматов",
         responses={**COMMON_RESPONSES})
def kgs_registries():
    return kgs_client.registries()


@app.post("/api/kgs/load_model", tags=["reference"],
          summary="Загрузка модели в KGS (portal сам модели не грузит)",
          description="Необязательный «прогрев» перед серией прогонов: "
                      "снимает задержку первой генерации. Для бэкенда "
                      "`ollama` может включать скачивание весов и длиться "
                      "минуты.",
          response_description="Ответ KGS как есть: загруженная модель и её "
                               "бэкенд",
          responses={**COMMON_RESPONSES})
def kgs_load_model(request: LoadModelRequest):
    return kgs_client.load_model(request.model, request.backend)


@app.get("/api/profiles", tags=["reference"],
         summary="Калибровочные профили TSM (прокси GET /profiles)",
         description="Справочник допустимых значений `config.profile_id`. "
                     "Профиль обязателен для прогонов с диагностикой "
                     "(`lang=ru`); пополняется калибровкой "
                     "`POST /api/calibrations`.",
         response_description="Ответ TSM как есть: карточки профилей с "
                              "энкодером и размером корпуса калибровки",
         responses={**COMMON_RESPONSES})
def tsm_profiles():
    return tsm_client.profiles()


@app.get("/api/profile-settings", tags=["reference"])
def profile_settings():
    return tsm_client.profile_settings()


@app.post("/api/profile-settings", tags=["reference"])
def edit_profile_settings(action: Literal["default", "default_encoder", "delete_profile", "add_encoder", "remove_encoder"], value: str):
    return tsm_client.edit_profile_settings(action, value)


@app.get("/api/profiles/{profile_id}", tags=["reference"],
         summary="Полный профиль TSM",
         description="Содержимое калибровочного профиля целиком: μ/σ по "
                     "осям, гиперпараметры, пороги и метрическая конвенция. "
                     "Нужно, когда расчёт надо воспроизвести или объяснить.",
         response_description="Ответ TSM как есть: профиль целиком",
         responses={**COMMON_RESPONSES, **ERR_404})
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


def _portal_html(name: str) -> str:
    html = (_WEB_DIR / name).read_text(encoding="utf-8")
    return html.replace("<head>", '<head>\n<script src="/static/theme.js"></script>', 1)


_DEVELOPER_LINKS = (
    ("/", "Новый прогон"), ("/history", "История"), ("/data", "Данные"),
    ("/tools", "Инструменты"), ("/settings", "Настройки"),
)
_DEVELOPER_TOOL_ROUTES = {"/models", "/isolated", "/experiments", "/studies", "/expert-studies", "/calibration"}
_USER_LINKS = (
    ("/user", "Создать реферат"), ("/user/history", "История"), ("/user/data", "Данные"),
)
DataToolView = Literal["upload", "statistics", "manage"]


def _nav_links(links: tuple[tuple[str, str], ...], current: str,
               section: Optional[str] = None) -> str:
    nav = []
    for path, label in links:
        active = ""
        if path == current:
            active = ' class="active" aria-current="page"'
        elif path == section:
            active = ' class="active" aria-current="location"'
        nav.append(f'<a href="{path}"{active}>{label}</a>')
    return "".join(nav)


def _navigation_page(name: str, nav: str, *, developer: bool = False,
                     data_view: Optional[DataToolView] = None) -> str:
    html = _portal_html(name)
    if data_view:
        html = html.replace("<main>", f'<main data-data-view="{data_view}">', 1)
    style = ' class="developer-nav"' if developer else ""
    return html.replace("<nav></nav>", f'<nav{style} aria-label="Основная навигация">{nav}</nav>', 1)


def _developer_page(name: str, current: str, *,
                    data_view: Optional[DataToolView] = None) -> HTMLResponse:
    section = "/tools" if current in _DEVELOPER_TOOL_ROUTES else None
    html = _navigation_page(name, _nav_links(_DEVELOPER_LINKS, current, section),
                            developer=True, data_view=data_view)
    return HTMLResponse(html, headers=_NO_CACHE)


def _user_page(name: str, current: str, *,
               data_view: Optional[DataToolView] = None) -> HTMLResponse:
    markup = _navigation_page(name, _nav_links(_USER_LINKS, current), data_view=data_view)
    if current == "/user/data":
        markup = markup.replace('href="/data"', 'href="/user/data"')
        markup = markup.replace('href="/data/tools/', 'href="/user/data/tools/')
        markup = markup.replace('action="/data"', 'action="/user/data"')
    markup = markup.replace("<body>", '<body class="user-ui">', 1)
    markup = markup.replace("</head>", '<link rel="stylesheet" href="/static/user.css">\n</head>', 1)
    return HTMLResponse(markup, headers=_NO_CACHE)


@app.get("/user", include_in_schema=False)
def user_page() -> HTMLResponse:
    return _user_page("user.html", "/user")


@app.get("/user/history", include_in_schema=False)
def user_history_page() -> HTMLResponse:
    return _user_page("user-history.html", "/user/history")


@app.get("/user/data", include_in_schema=False)
def user_data_page() -> HTMLResponse:
    return _user_page("data-catalog.html", "/user/data")


@app.get("/user/data/documents/{publication_id}", include_in_schema=False)
def user_data_document_page(publication_id: int) -> HTMLResponse:
    return _user_page("data-catalog.html", "/user/data")


@app.get("/user/data/tools/{view}", include_in_schema=False)
def user_data_tools_page(view: DataToolView) -> HTMLResponse:
    return _user_page("data.html", "/user/data", data_view=view)


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    return _developer_page("index.html", "/")


@app.get("/history", include_in_schema=False)
def history_page() -> HTMLResponse:
    return _developer_page("history.html", "/history")


@app.get("/models", include_in_schema=False)
def models_page() -> HTMLResponse:
    return _developer_page("models.html", "/models")


@app.get("/tools", include_in_schema=False)
def tools_page() -> HTMLResponse:
    return _developer_page("tools.html", "/tools")


@app.get("/isolated", include_in_schema=False)
def isolated_page():
    return _developer_page("isolated.html", "/isolated")


@app.get("/settings", include_in_schema=False)
def settings_page() -> HTMLResponse:
    return _developer_page("settings.html", "/settings")


@app.get("/experiments", include_in_schema=False)
def experiments_page() -> HTMLResponse:
    return _developer_page("experiments.html", "/experiments")


@app.get("/calibration", include_in_schema=False)
def calibration_page() -> HTMLResponse:
    return _developer_page("calibration.html", "/calibration")


@app.get("/studies", include_in_schema=False)
def studies_page() -> HTMLResponse:
    return _developer_page("studies.html", "/studies")


@app.get("/data", include_in_schema=False)
def data_page() -> HTMLResponse:
    return _developer_page("data-catalog.html", "/data")


@app.get("/data/documents/{publication_id}", include_in_schema=False)
def data_document_page(publication_id: int) -> HTMLResponse:
    return _developer_page("data-catalog.html", "/data")


@app.get("/data/tools/{view}", include_in_schema=False)
def data_tools_page(view: DataToolView) -> HTMLResponse:
    return _developer_page("data.html", "/data", data_view=view)


@app.get("/expert-studies", include_in_schema=False)
def expert_studies_page() -> HTMLResponse:
    return _developer_page("expert-studies.html", "/expert-studies")


@app.get("/expert", include_in_schema=False)
def expert_page() -> HTMLResponse:
    """Рабочее место эксперта — намеренно без навигации по порталу.

    Эксперт не должен видеть автоматические оценки: увидев Q или класс, он
    перестал бы быть независимым источником суждения.
    """
    return HTMLResponse(_portal_html("expert.html"), headers=_NO_CACHE)
