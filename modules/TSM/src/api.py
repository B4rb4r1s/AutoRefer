"""api.py — FastAPI-сервис TSM (бриф §5).

Простые синхронные эндпоинты, минимум полей. Контракт — финальный (Ф0);
эндпоинты с тяжёлой логикой возвращают 501 до реализации Ф1–Ф3, но схемы,
Swagger (/docs) и openapi.json — рабочие.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .config import settings
from .profile import ProfileError, list_profiles, load_profile
from .schemas import (
    CalibrateRequest,
    CalibrateResponse,
    DiagnoseFromMetricsRequest,
    DiagnoseRequest,
    DiagnoseResponse,
    HealthResponse,
    ProfileSummary,
)

app = FastAPI(
    title="TSM — диагностическая оценка качества рефератов",
    version="0.1.0-phase0",
    description=(
        "Владелец контракта /diagnose. Считает базовые метрики (ROUGE-L, "
        "BERTScore, сжатие), нормализует по калибровочному профилю, "
        "классифицирует (c1…c7) и считает метрику Q. Реализована Ф0 (каркас): "
        "/health и /profiles рабочие; /diagnose, /diagnose/from-metrics, "
        "/calibrate вернут 501 до Ф1–Ф3."
    ),
)

_NOT_READY = "Эндпоинт ещё не реализован (каркас Ф0). Логика придёт в Ф1–Ф3."


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        profiles_count=len(list_profiles(settings.profiles_dir)),
        db="configured" if settings.db_dsn else "unset",
    )


@app.get("/profiles", response_model=list[ProfileSummary], tags=["profiles"])
def get_profiles() -> list[ProfileSummary]:
    summaries: list[ProfileSummary] = []
    for p in list_profiles(settings.profiles_dir):
        summaries.append(ProfileSummary(
            profile_id=p.profile_id,
            label=p.label,
            created_at=p.created_at,
            encoder=p.metric_convention.encoder,
            corpus_size=p.meta.corpus_size,
        ))
    return summaries


@app.get("/profiles/{profile_id}", tags=["profiles"])
def get_profile(profile_id: str):
    try:
        return load_profile(settings.profiles_dir, profile_id)
    except ProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/diagnose", response_model=DiagnoseResponse, tags=["diagnose"])
def diagnose(req: DiagnoseRequest) -> DiagnoseResponse:
    # Контракт Ф0: persistence — только когда переданы ОБА идентификатора.
    if (req.publication_id is None) != (req.abstract_id is None):
        raise HTTPException(
            status_code=422,
            detail="publication_id и abstract_id должны быть заданы вместе "
                   "(или оба отсутствовать).",
        )
    raise HTTPException(status_code=501, detail=_NOT_READY)


@app.post("/diagnose/from-metrics", response_model=DiagnoseResponse, tags=["diagnose"])
def diagnose_from_metrics(req: DiagnoseFromMetricsRequest) -> DiagnoseResponse:
    raise HTTPException(status_code=501, detail=_NOT_READY)


@app.post("/calibrate", response_model=CalibrateResponse, tags=["calibrate"])
def calibrate_endpoint(req: CalibrateRequest) -> CalibrateResponse:
    raise HTTPException(status_code=501, detail=_NOT_READY)
