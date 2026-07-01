"""api.py — FastAPI-сервис KGS (бриф §6). Каркас Ф0.

Простые синхронные эндпоинты, минимум полей. Контракт — финальный (Ф0):
`/health`, `/models`, `/registries` рабочие; эндпоинты с тяжёлой логикой
(`/summarize`, `/iterate`, `/load_model`) возвращают 501 до реализации Ф1–Ф5,
но их схемы, Swagger (`/docs`) и openapi.json — рабочие.

KGS не содержит математики метрики/калибровки — за z/class/Q ходит в TSM.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .config import settings
from .generator import GeneratorService
from .schemas import (
    HealthResponse,
    IterateRequest,
    IterateResponse,
    LoadModelRequest,
    ModelInfo,
    ModelsResponse,
    RegistriesResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from .registries import FORMAT_IDS, INSTRUCTION_IDS

app = FastAPI(
    title="KGS — итерационное реферирование локальной LLM",
    version="0.1.2-phase1.5",
    description=(
        "Реферирование научных текстов локальной моделью с диагностической "
        "обратной связью от TSM (/diagnose — единственный источник метрики). "
        "Единый цикл на все режимы E1–E5 (пресеты поверх трёх флагов), "
        "best-so-far, T_max=5. Термины K передаёт portal."
    ),
)

# Сервис моделей (Ф1): перечень + ленивая загрузка/выбор. Веса грузятся только
# при обращении к модели (Ф5), импорт api их не тянет.
_gen_service = GeneratorService(settings)


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        backend=_gen_service.backend,
        model=_gen_service.default_model,
        dummy=settings.dummy,
        tsm_url=settings.tsm_url,
        db="configured" if settings.db_dsn else "unset",
    )


@app.get("/models", response_model=ModelsResponse, tags=["models"])
def get_models() -> ModelsResponse:
    return ModelsResponse(
        default=_gen_service.default_model,
        models=[ModelInfo(**m) for m in _gen_service.list()],
    )


@app.get("/registries", response_model=RegistriesResponse, tags=["registries"])
def get_registries() -> RegistriesResponse:
    """Реестры инструкций (6) и форматов (6) — для выбора ι/f в UI/портале."""
    return RegistriesResponse(
        instructions=list(INSTRUCTION_IDS),
        formats=list(FORMAT_IDS),
    )


@app.post("/load_model", tags=["models"])
def load_model(req: LoadModelRequest):
    # Реальная загрузка весов Transformers — Ф1.
    raise HTTPException(status_code=501, detail="Загрузка модели — Ф1")


@app.post("/summarize", response_model=SummarizeResponse, tags=["summarize"])
def summarize(req: SummarizeRequest):
    # Генератор (Ф1) + шаблон (Ф2) + вызов TSM /diagnose (Ф5).
    raise HTTPException(status_code=501, detail="Однопроходное реферирование — Ф1/Ф2/Ф5")


@app.post("/iterate", response_model=IterateResponse, tags=["iterate"])
def iterate(req: IterateRequest):
    # Итерационный цикл (Ф3) + пресеты E1–E5 (Ф4) + сервисная сборка (Ф5).
    raise HTTPException(status_code=501, detail="Итерационное реферирование — Ф3/Ф4/Ф5")
