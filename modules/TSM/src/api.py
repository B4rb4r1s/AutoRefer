"""api.py — FastAPI-сервис TSM (бриф §5).

Простые синхронные эндпоинты, минимум полей. Контракт — финальный (Ф0);
эндпоинты с тяжёлой логикой возвращают 501 до реализации Ф1–Ф3, но схемы,
Swagger (/docs) и openapi.json — рабочие.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from . import calibration, db, service
from .config import settings
from .profile import CalibrationProfile, ProfileError, list_profiles, load_profile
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
    version="0.4.0-phase4",
    description=(
        "Владелец контракта /diagnose. Считает базовые метрики (ROUGE-L, "
        "BERTScore, сжатие) конвенцией профиля, нормализует по калибровочному "
        "профилю, классифицирует (c1…c7) и считает метрику Q. BERTScore требует "
        "torch (сервер/GPU)."
    ),
)


def _load_or_404(profile_id: str) -> CalibrationProfile:
    try:
        return load_profile(settings.profiles_dir, profile_id)
    except ProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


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
    # Persistence — только когда переданы ОБА идентификатора (решение Ф0).
    if (req.publication_id is None) != (req.abstract_id is None):
        raise HTTPException(
            status_code=422,
            detail="publication_id и abstract_id должны быть заданы вместе "
                   "(или оба отсутствовать).",
        )
    profile = _load_or_404(req.profile_id)
    try:
        metrics, z, cls, q = service.diagnose_texts(
            profile, req.original_text, req.summary_text)
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if req.publication_id is not None and req.abstract_id is not None:
        writer = db.get_writer()
        if writer is not None:
            writer.write_base_metrics(
                req.publication_id, req.abstract_id, metrics,
                comparison_type=db.COMPARISON_DIAGNOSIS,
            )
    return DiagnoseResponse(z=z, diag_class=cls, q=q, metrics=metrics)


@app.post("/diagnose/from-metrics", response_model=DiagnoseResponse, tags=["diagnose"])
def diagnose_from_metrics(req: DiagnoseFromMetricsRequest) -> DiagnoseResponse:
    profile = _load_or_404(req.profile_id)
    try:
        z, cls, q = service.diagnose_from_metrics(
            profile, req.s_lex, req.s_sem, req.s_comp)
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DiagnoseResponse(z=z, diag_class=cls, q=q, metrics=None)


@app.post("/calibrate", response_model=CalibrateResponse, tags=["calibrate"])
def calibrate_endpoint(req: CalibrateRequest) -> CalibrateResponse:
    try:
        profile = calibration.calibrate(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CalibrateResponse(
        profile_id=profile.profile_id,
        corpus_size=profile.meta.corpus_size or 0,
        outliers_removed=int(profile.meta.outliers.get("count", 0)),
        method=profile.meta.method or "plain",
        normality_p=profile.meta.normality_p,
    )
