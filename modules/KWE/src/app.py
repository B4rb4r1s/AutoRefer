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
from .extractors import DEFAULT_METHOD, MethodUnavailableError, build_registry
from .kwe_types import (
    BulkResponse,
    ExtractRequest,
    ExtractionOutput,
    HealthResponse,
    MethodsResponse,
    ServiceInfo,
)
from .config import ExtractionConfig, load_config, settings
from .service import KeywordExtractionService
from .utils.logging import get_logger

logger = get_logger(__name__)

DESCRIPTION = """\
Извлечение ключевых терминов из русскоязычных научных текстов.

Основной метод (`dep_tree`, по умолчанию) — **рекурсивный обход дерева
синтаксических зависимостей** (Stanza) с многофакторным ранжированием
кандидатов по четырём признакам: TF-IDF, C-value, TextRank, позиционный.
Постобработка: дедупликация по леммам и опциональное семантическое слияние
близких терминов (fastText или русскоязычный BERT — см. `embedding_backend`).

Дополнительно доступны базовые методы извлечения (линии сравнения Главы 4):
TF-IDF, RAKE, YAKE, TextRank, SpaCy, KeyBERT, ruTermExtract — выбор
параметром `method`, перечень и параметры — `GET /methods`. Формат
результата един для всех методов.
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


# Реестр методов извлечения (бриф §4); dep_tree получает сервис лениво,
# бейзлайны от загрузки основного пайплайна не зависят.
registry = build_registry(_service)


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
          description="Метод выбирается полем `method` (по умолчанию "
                      "`dep_tree` — обход дерева зависимостей; перечень — "
                      "`GET /methods`). Параметры метода — `params`; для "
                      "dep_tree это переопределения ExtractionConfig "
                      "(`top_k`, `dep_max_depth`, `semantic_merge_threshold`…).",
          responses={
              400: {"description": "Метод недоступен (нет зависимости)"},
              404: {"description": "Неизвестный метод"},
              422: {"description": "Некорректные params/config_overrides"},
              500: {"description": "Ошибка извлечения"},
              503: {"description": "Сервис ещё инициализируется"},
          })
async def extract_keywords(request: ExtractRequest):
    return _extract_one(request)


@app.get("/methods", response_model=MethodsResponse, tags=["extraction"],
         summary="Перечень методов извлечения",
         description="Все зарегистрированные методы с доступностью в текущем "
                     "окружении и описанием параметров; недоступные методы "
                     "включены с причиной (`unavailable_reason`).")
async def list_methods():
    return MethodsResponse(
        methods=[extractor.info() for extractor in registry.values()],
        default=DEFAULT_METHOD,
    )


@app.post("/bulk", response_model=BulkResponse, tags=["extraction"],
          summary="Извлечь термины из списка текстов",
          description="Синхронная обработка списка документов; каждый "
                      "запрос может задавать свой `method`. Для пакетной "
                      "обработки корпуса из БД планируется отдельный "
                      "`/batch` (бриф §5).",
          responses={
              400: {"description": "Метод недоступен (нет зависимости)"},
              404: {"description": "Неизвестный метод"},
              422: {"description": "Некорректные params/config_overrides"},
              500: {"description": "Ошибка извлечения"},
              503: {"description": "Сервис ещё инициализируется"},
          })
async def extract_bulk(requests: List[ExtractRequest]):
    results = [_extract_one(req) for req in requests]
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
