"""
FastAPI REST API сервиса извлечения ключевых терминов (KWE).

Swagger UI: /docs, спецификация: /openapi.json
(экспорт в файл — scripts/export_openapi.py).
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import ValidationError

from . import __version__
from .ablation import CANONICAL_PRESETS, Configuration, AblationRunner
from .origin_analysis import OriginRunner
from .batch import BatchRunner
from .extractors import DEFAULT_METHOD, MethodUnavailableError, build_registry
from .evaluation import MatchMode, evaluate_from_db, export_summary
from .kwe_types import (
    AblationListResponse,
    AblationRequest,
    AblationStartResponse,
    AblationStatus,
    BatchListResponse,
    BatchRequest,
    BatchStartResponse,
    BatchStatus,
    BulkResponse,
    ErrorResponse,
    EvaluationRequest,
    EvaluationResponse,
    ExtractRequest,
    ExtractionOutput,
    HealthResponse,
    MethodsResponse,
    OriginListResponse,
    OriginRequest,
    OriginStartResponse,
    OriginStatus,
    ServiceInfo,
)
from .config import ExtractionConfig, load_config, settings
from .service import KeywordExtractionService
from .utils.logging import get_logger

logger = get_logger(__name__)

DESCRIPTION = """\
**Назначение.** Сервис принимает русскоязычный научный текст и возвращает
ранжированный список ключевых терминов.

**Основной метод** (`dep_tree`, по умолчанию) — рекурсивный обход дерева
синтаксических зависимостей (Stanza) с многофакторным ранжированием
кандидатов по четырём признакам: TF-IDF, C-value, TextRank, позиционный.
Постобработка: дедупликация по леммам и опциональное семантическое слияние
близких терминов (fastText или русскоязычный BERT — см. `embedding_backend`).
Термины приводятся к согласованному именительному падежу.

**Базовые методы** (линии сравнения): TF-IDF, RAKE, YAKE, TextRank, SpaCy,
KeyBERT, ruTermExtract — выбор параметром `method`, перечень и параметры —
`GET /methods`. **Формат результата един для всех методов.**

### Что нужно знать интегратору

- **Холодный старт.** Первый вызов `/extract` инициализирует Stanza и
  корпусную статистику — это около двух минут, в течение которых запрос
  висит. Ставьте таймаут клиента от 600 с. `GET /health` при этом отвечает
  сразу, поле `models_loaded` показывает готовность пайплайна.
- **Сервис русскоязычный.** Морфология и синтаксис — русские модели.
- **Поля результата.** `surface_form` — термин как в тексте,
  `normalized_surface_form` — он же в согласованном именительном падеже (это
  то, что обычно нужно), `canonical_lemma_form` — список лемм,
  `score` — оценка, `origin` — какие стратегии породили кандидата.
- **Синхронные и фоновые операции.** `/extract`, `/bulk`, `/evaluation`
  отвечают сразу. `/batch`, `/ablation`, `/origin-analysis` возвращают
  `202` и `task_id`: результат забирается опросом `GET …/{task_id}`.
  **Статусы задач живут в памяти процесса** и не переживают его перезапуск.
- **Операции с БД** (`/batch`, `/evaluation`, `/ablation`,
  `/origin-analysis`) читают и пишут общую базу проекта.

**Ошибки.** Любой отказ возвращает JSON вида `{"detail": "…"}`. Коды:
`400` — метод недоступен (не установлена зависимость), `404` — неизвестный
метод или задача, `409` — задача уже завершена, `422` — некорректные
параметры, `500` — сбой извлечения или БД, `503` — сервис ещё
инициализируется.
"""

TAGS_METADATA = [
    {"name": "service",
     "description": "Живость, версия и действующая конфигурация извлечения."},
    {"name": "extraction",
     "description": "Синхронное извлечение терминов из текста или списка "
                    "текстов и перечень доступных методов. Основной контракт "
                    "сервиса."},
    {"name": "batch",
     "description": "Фоновая обработка выборки корпуса из БД с записью "
                    "терминов в `publication_keywords`. Готовит данные для "
                    "оценки методов."},
    {"name": "evaluation",
     "description": "Сравнение извлечённых терминов с авторскими ключевыми "
                    "словами: F1@k, MAP, Coverage в трёх режимах совпадения."},
    {"name": "ablation",
     "description": "Исследовательские прогоны: вклад компонентов основного "
                    "метода (абляция) и вклад стратегий генерации кандидатов "
                    "по полю `origin`. Фоновые задачи."},
]


def _err(description: str) -> dict:
    """Описание ошибочного ответа с указанием формы тела (`{\"detail\": …}`)."""
    return {"model": ErrorResponse, "description": description}


ERR_METHOD_400 = _err("Метод недоступен: не установлена его зависимость "
                      "(причина — в `GET /methods`)")
ERR_METHOD_404 = _err("Неизвестный метод извлечения")
ERR_TASK_404 = _err("Задача с таким `task_id` не найдена (в том числе после "
                    "перезапуска сервиса — статусы хранятся в памяти)")
ERR_TASK_409 = _err("Задача уже завершена — отменять нечего")
ERR_PARAMS_422 = _err("Некорректные параметры запроса")
ERR_INTERNAL_500 = _err("Внутренняя ошибка: сбой извлечения или недоступная БД")
ERR_WARMUP_503 = _err("Сервис ещё инициализируется (грузятся модели) — "
                      "повторите запрос позже")

# Global service instance (initialized on startup)
extraction_service: KeywordExtractionService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize service on startup"""
    global extraction_service
    config = load_config()
    extraction_service = KeywordExtractionService(config)
    logger.info("Keyword Extraction Service initialized")
    yield


app = FastAPI(
    title="KWE — извлечение ключевых терминов",
    summary="Ключевые термины русскоязычных научных текстов обходом дерева "
            "синтаксических зависимостей",
    description=DESCRIPTION,
    version=__version__,
    openapi_tags=TAGS_METADATA,
    servers=[
        {"url": "/", "description": "Текущий хост (так открыт этот Swagger)"},
        {"url": "http://kwe:8008", "description": "Имя сервиса внутри сети docker compose"},
        {"url": "http://localhost:8008", "description": "Локальный запуск"},
    ],
    lifespan=lifespan,
)


def _service() -> KeywordExtractionService:
    """Вернуть инициализированный сервис или 503 (ещё грузятся модели)."""
    if extraction_service is None:
        raise HTTPException(status_code=503,
                            detail="Сервис инициализируется, повторите запрос позже")
    return extraction_service


# Реестр методов извлечения (бриф §4); dep_tree получает сервис лениво,
# бейзлайны от загрузки основного пайплайна не зависят.
registry = build_registry(_service)

# Пакетная обработка корпуса из БД (бриф §5): фоновые задачи в памяти процесса
batch_runner = BatchRunner(registry)

# Абляционное исследование основного метода (бриф §4): фоновые задачи,
# прогоняет dep_tree с наборами оверрайдов и считает метрики.
ablation_runner = AblationRunner(_service)

# Анализ вклада стратегий по origin (ответ на M1): доля авторских КС,
# обеспеченных эксклюзивно каждой стратегией генерации.
origin_runner = OriginRunner(_service)


def _validate_methods(methods: list) -> None:
    """404 — неизвестный метод, 400 — недоступный (до запуска фона)."""
    for name in methods:
        extractor = registry.get(name)
        if extractor is None:
            raise HTTPException(
                status_code=404,
                detail=f"Неизвестный метод '{name}'; доступные: {sorted(registry)}")
        ok, reason = extractor.availability()
        if not ok:
            raise HTTPException(
                status_code=400,
                detail=f"Метод '{name}' недоступен: {reason}")


def _extract_one(request: ExtractRequest) -> ExtractionOutput:
    extractor = registry.get(request.method)
    if extractor is None:
        raise HTTPException(
            status_code=404,
            detail=f"Неизвестный метод '{request.method}'; "
                   f"доступные: {sorted(registry)}")

    # Для dep_tree параметры = переопределения ExtractionConfig;
    # config_overrides — легаси-синоним (приоритет у params).
    params = dict(request.config_overrides or {})
    params.update(request.params or {})

    doc_id = request.doc_id or str(uuid.uuid4())
    try:
        return extractor.extract_output(
            request.text, doc_id=doc_id,
            top_k=request.top_k, params=params or None)
    except MethodUnavailableError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except ValidationError as e:
        raise HTTPException(
            status_code=422,
            detail=f"Некорректные params/config_overrides: {e.errors()}",
        ) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Extraction failed (doc_id={doc_id}, "
                         f"method={request.method})")
        raise HTTPException(status_code=500, detail=str(e)) from e


_WEB_DIR = Path(__file__).resolve().parents[1] / "web"


@app.get("/", include_in_schema=False)
async def ui():
    """Веб-интерфейс KWE (vanilla JS, отдаётся самим сервисом)."""
    return FileResponse(_WEB_DIR / "index.html", media_type="text/html")


@app.get("/info", response_model=ServiceInfo, tags=["service"],
         summary="Информация о сервисе",
         description="Имя и версия сервиса. Корень `/` занят веб-интерфейсом, "
                     "поэтому версия отдаётся здесь.",
         response_description="Имя сервиса, его версия и статус процесса")
async def info():
    return ServiceInfo(
        service="KWE — Keyword Extraction API",
        version=__version__,
        status="ready",
    )


@app.get("/health", response_model=HealthResponse, tags=["service"],
         summary="Готовность сервиса",
         description="Проверка живости; `models_loaded` — инициализирован ли "
                     "пайплайн извлечения (модели загружаются на старте). "
                     "Отвечает мгновенно, даже пока модели ещё грузятся, — "
                     "годится как liveness-проба.",
         response_description="Процесс жив; `models_loaded` показывает, "
                              "готов ли основной метод принимать запросы")
async def health_check():
    return HealthResponse(
        status="healthy",
        service="keyword-extraction",
        models_loaded=extraction_service is not None,
    )


@app.post("/extract", response_model=ExtractionOutput, tags=["extraction"],
          summary="Извлечь ключевые термины из текста",
          description="Метод выбирается полем `method` (по умолчанию "
                      "`dep_tree` — обход дерева зависимостей; перечень — "
                      "`GET /methods`). Параметры метода — `params`; для "
                      "dep_tree это переопределения ExtractionConfig "
                      "(`top_k`, `dep_max_depth`, `semantic_merge_threshold`…). "
                      "Первый вызов после старта инициализирует модели и "
                      "занимает около двух минут — держите таймаут от 600 с.",
          response_description="Термины, отсортированные по убыванию `score`; "
                               "`processing_meta.method` фиксирует, каким "
                               "методом получен результат",
          responses={400: ERR_METHOD_400, 404: ERR_METHOD_404,
                     422: ERR_PARAMS_422, 500: ERR_INTERNAL_500,
                     503: ERR_WARMUP_503})
async def extract_keywords(request: ExtractRequest):
    return _extract_one(request)


@app.get("/methods", response_model=MethodsResponse, tags=["extraction"],
         summary="Перечень методов извлечения",
         description="Все зарегистрированные методы с доступностью в текущем "
                     "окружении и описанием параметров; недоступные методы "
                     "включены с причиной (`unavailable_reason`). Это "
                     "справочник допустимых значений поля `method`.",
         response_description="Перечень методов с их параметрами и "
                              "доступностью, плюс метод по умолчанию")
async def list_methods():
    return MethodsResponse(
        methods=[extractor.info() for extractor in registry.values()],
        default=DEFAULT_METHOD,
    )


@app.post("/bulk", response_model=BulkResponse, tags=["extraction"],
          summary="Извлечь термины из списка текстов",
          description="Синхронная обработка списка документов; каждый "
                      "запрос может задавать свой `method`. Документы "
                      "обрабатываются последовательно, поэтому время ответа "
                      "растёт линейно — для корпуса из БД используйте "
                      "фоновый `POST /batch`.",
          response_description="Результаты в порядке входных запросов и их "
                               "количество",
          responses={400: ERR_METHOD_400, 404: ERR_METHOD_404,
                     422: ERR_PARAMS_422, 500: ERR_INTERNAL_500,
                     503: ERR_WARMUP_503})
async def extract_bulk(requests: List[ExtractRequest]):
    results = [_extract_one(req) for req in requests]
    return BulkResponse(results=results, total=len(results))


@app.post("/batch", response_model=BatchStartResponse, status_code=202,
          tags=["batch"],
          summary="Запустить пакетную обработку выборки из БД",
          description="Прогон методов над публикациями из общей БД "
                      "(фильтры `source`/`tag`, целевой корпус — "
                      "source='480') с записью терминов в "
                      "`publication_keywords` по методам. Выполняется в "
                      "фоне; статус — `GET /batch/{task_id}`. Метод "
                      "dep_tree требует инициализированного сервиса. "
                      "Публикации с уже извлечёнными терминами этого метода "
                      "пропускаются (`overwrite: true` — перезаписать).",
          response_description="Задача принята: идентификатор для опроса "
                               "статуса и её начальное состояние",
          responses={400: ERR_METHOD_400, 404: ERR_METHOD_404,
                     503: ERR_WARMUP_503})
async def start_batch(request: BatchRequest):
    _validate_methods(request.methods)
    if "dep_tree" in request.methods:
        _service()  # 503, пока основной пайплайн не инициализирован
    task = batch_runner.start(
        methods=request.methods, source=request.source, tag=request.tag,
        top_k=request.top_k, params=request.params,
        overwrite=request.overwrite, limit=request.limit, dsn=request.dsn,
    )
    return BatchStartResponse(task_id=task.task_id, status=task.status)


@app.get("/batch", response_model=BatchListResponse, tags=["batch"],
         summary="Список задач пакетной обработки",
         description="Задачи текущего процесса (история не переживает "
                     "рестарт сервиса).",
         response_description="Все известные процессу задачи с их статусами "
                              "и прогрессом")
async def list_batches():
    return BatchListResponse(
        tasks=[BatchStatus(**t.to_status()) for t in batch_runner.list()])


@app.get("/batch/{task_id}", response_model=BatchStatus, tags=["batch"],
         summary="Статус и прогресс задачи",
         description="Опрашивайте этот метод, пока `status` не станет `done`, "
                     "`failed` или `cancelled`.",
         response_description="Статус задачи и счётчики: обработано, "
                              "пропущено, с ошибкой",
         responses={404: ERR_TASK_404})
async def batch_status(task_id: str):
    task = batch_runner.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Задача {task_id} не найдена")
    return BatchStatus(**task.to_status())


@app.post("/batch/{task_id}/cancel", response_model=BatchStatus, tags=["batch"],
          summary="Отменить задачу",
          description="Мягкая отмена: поток остановится на границе "
                      "публикации; уже записанные термины остаются в БД.",
          response_description="Состояние задачи после запроса отмены",
          responses={404: ERR_TASK_404, 409: ERR_TASK_409})
async def cancel_batch(task_id: str):
    task = batch_runner.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Задача {task_id} не найдена")
    if task.status in ("done", "failed", "cancelled"):
        raise HTTPException(status_code=409,
                            detail=f"Задача уже завершена ({task.status})")
    batch_runner.cancel(task_id)
    return BatchStatus(**task.to_status())


@app.post("/ablation", response_model=AblationStartResponse, status_code=202,
          tags=["ablation"],
          summary="Запустить абляционное исследование",
          description="Прогоняет основной метод (dep_tree) с наборами "
                      "оверрайдов (стратегии генерации кандидатов, "
                      "нормализация формы) над подвыборкой корпуса и считает "
                      "метрики против авторских КС. По умолчанию — 4 "
                      "канонических конфигурации. Выполняется в фоне; "
                      "статус и таблица — `GET /ablation/{task_id}`. "
                      "Семантическое слияние в абляции отключено. Требует БД "
                      "с авторскими ключевыми словами.",
          response_description="Задача принята: идентификатор для опроса "
                               "статуса и её начальное состояние",
          responses={422: ERR_PARAMS_422, 503: ERR_WARMUP_503})
async def start_ablation(request: AblationRequest):
    _service()  # dep_tree требует инициализированного пайплайна (503)
    try:
        match_mode = MatchMode(request.match_mode)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"Неизвестный режим совпадения '{request.match_mode}'")
    if request.configs:
        configs = [Configuration(
            name=c.name, isolates=c.isolates,
            overrides={"use_dep_candidates": c.use_dep_candidates,
                       "use_single_candidates": c.use_single_candidates,
                       "use_ngram_candidates": c.use_ngram_candidates,
                       "normalize_phrases": c.normalize_phrases})
            for c in request.configs]
    else:
        configs = CANONICAL_PRESETS
    task = ablation_runner.start(
        configs=configs, source=request.source, tag=request.tag,
        limit=request.limit, top_k=request.top_k, match_mode=match_mode,
        k_values=request.k_values, export=request.export, dsn=request.dsn)
    return AblationStartResponse(task_id=task.task_id, status=task.status)


@app.get("/ablation", response_model=AblationListResponse, tags=["ablation"],
         summary="Список задач абляции",
         description="Задачи текущего процесса (история не переживает "
                     "рестарт сервиса).",
         response_description="Все известные процессу задачи абляции с их "
                              "статусами")
async def list_ablations():
    return AblationListResponse(
        tasks=[AblationStatus(**t.to_status()) for t in ablation_runner.list()])


@app.get("/ablation/{task_id}", response_model=AblationStatus, tags=["ablation"],
         summary="Статус, прогресс и таблица результатов",
         description="По завершении задачи в ответе появляется таблица "
                     "«конфигурация × метрика» и пути экспортированных файлов.",
         response_description="Статус, прогресс и — для завершённой задачи — "
                              "таблица метрик по конфигурациям",
         responses={404: ERR_TASK_404})
async def ablation_status(task_id: str):
    task = ablation_runner.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Задача {task_id} не найдена")
    return AblationStatus(**task.to_status())


@app.post("/ablation/{task_id}/cancel", response_model=AblationStatus,
          tags=["ablation"], summary="Отменить задачу абляции",
          description="Мягкая отмена: поток остановится на границе документа.",
          response_description="Состояние задачи после запроса отмены",
          responses={404: ERR_TASK_404, 409: ERR_TASK_409})
async def cancel_ablation(task_id: str):
    task = ablation_runner.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Задача {task_id} не найдена")
    if task.status in ("done", "failed", "cancelled"):
        raise HTTPException(status_code=409,
                            detail=f"Задача уже завершена ({task.status})")
    ablation_runner.cancel(task_id)
    return AblationStatus(**task.to_status())


@app.post("/origin-analysis", response_model=OriginStartResponse, status_code=202,
          tags=["ablation"],
          summary="Вклад стратегий генерации по origin (ответ на M1)",
          description="Доля совпавших авторских КС, обеспеченных эксклюзивно "
                      "каждой стратегией генерации (dep / n-граммы / "
                      "одиночные), не зависящая от эффекта разбавления. "
                      "Два варианта: генеративный (весь пул кандидатов) и "
                      "доставленный (top-k). Считается сразу по нескольким "
                      "режимам совпадения. Фоновая задача; результат — "
                      "`GET /origin-analysis/{task_id}`. Требует БД с "
                      "авторскими ключевыми словами.",
          response_description="Задача принята: идентификатор для опроса "
                               "статуса и её начальное состояние",
          responses={422: ERR_PARAMS_422, 503: ERR_WARMUP_503})
async def start_origin(request: OriginRequest):
    _service()
    try:
        modes = [MatchMode(m) for m in request.match_modes]
    except ValueError:
        raise HTTPException(status_code=422, detail="Неизвестный режим совпадения")
    task = origin_runner.start(
        source=request.source, tag=request.tag, limit=request.limit,
        top_k=request.top_k, match_modes=modes, export=request.export,
        dsn=request.dsn)
    return OriginStartResponse(task_id=task.task_id, status=task.status)


@app.get("/origin-analysis", response_model=OriginListResponse, tags=["ablation"],
         summary="Список задач анализа вклада",
         description="Задачи текущего процесса (история не переживает "
                     "рестарт сервиса).",
         response_description="Все известные процессу задачи анализа вклада")
async def list_origin():
    return OriginListResponse(
        tasks=[OriginStatus(**t.to_status()) for t in origin_runner.list()])


@app.get("/origin-analysis/{task_id}", response_model=OriginStatus,
         tags=["ablation"], summary="Статус и таблица вклада",
         description="По завершении задачи в ответе появляется декомпозиция "
                     "вклада стратегий: эксклюзивный вклад дерева, n-грамм, "
                     "одиночных существительных и совместные совпадения — "
                     "в генеративном и доставленном вариантах.",
         response_description="Статус, прогресс и — для завершённой задачи — "
                              "таблица вклада стратегий по режимам совпадения",
         responses={404: ERR_TASK_404})
async def origin_status(task_id: str):
    task = origin_runner.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Задача {task_id} не найдена")
    return OriginStatus(**task.to_status())


@app.post("/origin-analysis/{task_id}/cancel", response_model=OriginStatus,
          tags=["ablation"], summary="Отменить задачу анализа вклада",
          description="Мягкая отмена: поток остановится на границе документа.",
          response_description="Состояние задачи после запроса отмены",
          responses={404: ERR_TASK_404, 409: ERR_TASK_409})
async def cancel_origin(task_id: str):
    task = origin_runner.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Задача {task_id} не найдена")
    if task.status in ("done", "failed", "cancelled"):
        raise HTTPException(status_code=409,
                            detail=f"Задача уже завершена ({task.status})")
    origin_runner.cancel(task_id)
    return OriginStatus(**task.to_status())


@app.post("/evaluation", response_model=EvaluationResponse, tags=["evaluation"],
          summary="Оценка методов против авторских ключевых слов",
          description="Сравнение извлечённых терминов (готовит `/batch`) с "
                      "авторскими КС из БД на выборке корпуса: F1@k, MAP, "
                      "Coverage; режимы совпадения exact/lemma/partial. "
                      "Синхронно; для больших выборок используйте `limit`. "
                      "Таблица «метод × метрика» дополнительно "
                      "экспортируется в CSV/Markdown/LaTeX. Документы без "
                      "авторских ключевых слов в оценке не участвуют; база "
                      "документов одинакова для всех методов, поэтому "
                      "колонки таблицы сравнимы между собой.",
          response_description="Сводная таблица «метод × метрика» (P@k, R@k, "
                               "F1@k, MAP, Coverage) и пути "
                               "экспортированных файлов",
          responses={422: ERR_PARAMS_422, 500: ERR_INTERNAL_500})
async def run_evaluation(request: EvaluationRequest):
    try:
        match_mode = MatchMode(request.match_mode)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"Неизвестный режим совпадения '{request.match_mode}'; "
                   f"доступны: {[m.value for m in MatchMode]}")
    try:
        summary = evaluate_from_db(
            source=request.source, tag=request.tag, limit=request.limit,
            methods=request.methods, match_mode=match_mode,
            k_values=request.k_values, dsn=request.dsn,
        )
        export_files = export_summary(summary, request.export)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return EvaluationResponse(**summary, export_files=export_files)


@app.get("/config", response_model=ExtractionConfig, tags=["service"],
         summary="Текущая конфигурация извлечения",
         description="Полный `ExtractionConfig`; имена полей — допустимые "
                     "ключи `params`/`config_overrides` в `/extract` и "
                     "`/bulk`. Показывает значения, действующие в этом "
                     "экземпляре сервиса.",
         response_description="Действующая конфигурация основного метода со "
                              "всеми значениями по умолчанию",
         responses={503: ERR_WARMUP_503})
async def get_config():
    return _service().config


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
