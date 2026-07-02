"""
FastAPI REST API сервиса извлечения ключевых терминов (KWE).

Swagger UI: /docs, спецификация: /openapi.json
(экспорт в файл — scripts/export_openapi.py).
"""
from contextlib import asynccontextmanager
from typing import List
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from . import __version__
from .kwe_types import (
    BulkResponse,
    Document,
    ExtractRequest,
    ExtractionOutput,
    HealthResponse,
    ServiceInfo,
)
from .config import ExtractionConfig, load_config, settings
from .service import KeywordExtractionService
from .utils.logging import get_logger

logger = get_logger(__name__)

DESCRIPTION = """\
Извлечение ключевых терминов из русскоязычных научных текстов.

Основной метод — **рекурсивный обход дерева синтаксических зависимостей**
(Stanza) с многофакторным ранжированием кандидатов по четырём признакам:
TF-IDF, C-value, TextRank, позиционный. Постобработка: дедупликация по леммам
и опциональное семантическое слияние близких терминов (fastText или
русскоязычный BERT — см. `embedding_backend` в конфигурации).

Параметры извлечения можно переопределить на один запрос через
`config_overrides` (см. `GET /config` — полный список полей и текущие значения).
"""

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
    title="KWE — Keyword Extraction API",
    description=DESCRIPTION,
    version=__version__,
    lifespan=lifespan,
)


def _service() -> KeywordExtractionService:
    """Вернуть инициализированный сервис или 503 (ещё грузятся модели)."""
    if extraction_service is None:
        raise HTTPException(status_code=503,
                            detail="Сервис инициализируется, повторите запрос позже")
    return extraction_service


def _extract_one(service: KeywordExtractionService,
                 request: ExtractRequest) -> ExtractionOutput:
    doc = Document(
        doc_id=request.doc_id or str(uuid.uuid4()),
        text=request.text,
        meta=request.meta or {},
    )
    try:
        return service.extract(doc, request.config_overrides)
    except ValidationError as e:
        raise HTTPException(
            status_code=422,
            detail=f"Некорректные config_overrides: {e.errors()}",
        ) from e
    except Exception as e:
        logger.exception(f"Extraction failed (doc_id={doc.doc_id})")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/", response_model=ServiceInfo, tags=["service"],
         summary="Информация о сервисе")
async def root():
    return ServiceInfo(
        service="KWE — Keyword Extraction API",
        version=__version__,
        status="ready",
    )


@app.get("/health", response_model=HealthResponse, tags=["service"],
         summary="Готовность сервиса",
         description="Проверка живости; `models_loaded` — инициализирован ли "
                     "пайплайн извлечения (модели загружаются на старте).")
async def health_check():
    return HealthResponse(
        status="healthy",
        service="keyword-extraction",
        models_loaded=extraction_service is not None,
    )


@app.post("/extract", response_model=ExtractionOutput, tags=["extraction"],
          summary="Извлечь ключевые термины из текста",
          description="Извлечение основным методом (обход дерева зависимостей). "
                      "Параметры на один запрос — `config_overrides` "
                      "(например `top_k`, `dep_max_depth`, "
                      "`semantic_merge_threshold`, `use_semantic_merging`).",
          responses={
              422: {"description": "Некорректные config_overrides"},
              500: {"description": "Ошибка извлечения"},
              503: {"description": "Сервис ещё инициализируется"},
          })
async def extract_keywords(request: ExtractRequest):
    return _extract_one(_service(), request)


@app.post("/bulk", response_model=BulkResponse, tags=["extraction"],
          summary="Извлечь термины из списка текстов",
          description="Синхронная обработка списка документов тем же "
                      "пайплайном; порядок результатов соответствует порядку "
                      "запросов. Для пакетной обработки корпуса из БД "
                      "планируется отдельный `/batch` (бриф §5).",
          responses={
              422: {"description": "Некорректные config_overrides"},
              500: {"description": "Ошибка извлечения"},
              503: {"description": "Сервис ещё инициализируется"},
          })
async def extract_bulk(requests: List[ExtractRequest]):
    service = _service()
    results = [_extract_one(service, req) for req in requests]
    return BulkResponse(results=results, total=len(results))


@app.get("/config", response_model=ExtractionConfig, tags=["service"],
         summary="Текущая конфигурация извлечения",
         description="Полный `ExtractionConfig`; имена полей — допустимые "
                     "ключи `config_overrides` в `/extract` и `/bulk`.")
async def get_config():
    return _service().config


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
