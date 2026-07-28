"""api.py — FastAPI-сервис TSM (бриф §5).

Простые синхронные эндпоинты, минимум полей. Контракт — финальный (Ф0);
эндпоинты с тяжёлой логикой возвращают 501 до реализации Ф1–Ф3, но схемы,
Swagger (/docs) и openapi.json — рабочие.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from . import calibration, db, service, validation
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
    QComponents,
    RankingAnalyzeRequest,
    ValidationRequest,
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
        metrics, z, cls, q, components = service.diagnose_texts(
            profile, req.original_text, req.summary_text,
            target_words=req.target_words)
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if req.publication_id is not None and req.abstract_id is not None:
        writer = db.get_writer()
        if writer is not None:
            writer.write_base_metrics(
                req.publication_id, req.abstract_id, metrics,
                comparison_type=db.COMPARISON_DIAGNOSIS,
            )
    return DiagnoseResponse(z=z, diag_class=cls, q=q, metrics=metrics,
                            components=QComponents(**components))


@app.post("/diagnose/from-metrics", response_model=DiagnoseResponse, tags=["diagnose"])
def diagnose_from_metrics(req: DiagnoseFromMetricsRequest) -> DiagnoseResponse:
    profile = _load_or_404(req.profile_id)
    try:
        z, cls, q, components = service.diagnose_from_metrics(
            profile, req.s_lex, req.s_sem, req.s_comp,
            mu_comp_override=req.target_comp_mean)
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DiagnoseResponse(z=z, diag_class=cls, q=q, metrics=None,
                            components=QComponents(**components))


def _auto_for_abstracts(profile, abstract_ids: list[int]) -> tuple[dict, int]:
    """Автоматические оценки по рефератам: {abstract_id: {Q,…,ROUGE-L,BERTScore}}.

    Метрики берутся из `similarity_metrics` (повторный BERTScore не нужен) и
    нормализуются профилем. Рефераты без всех трёх сохранённых метрик
    пропускаются (второе значение кортежа — их число).
    """
    stored = db.read_metrics_for_abstracts(settings.db_dsn, abstract_ids)
    result, skipped = {}, 0
    for abstract_id in abstract_ids:
        metrics = stored.get(abstract_id) or {}
        s_lex = metrics.get(settings.metric_name_lex)
        s_sem = metrics.get(settings.metric_name_sem)
        s_comp = metrics.get(settings.metric_name_comp)
        if None in (s_lex, s_sem, s_comp):
            skipped += 1
            continue
        _z, _cls, q, components = service.diagnose_from_metrics(
            profile, s_lex, s_sem, s_comp)
        result[abstract_id] = {"Q": q, **components,
                               "ROUGE-L": s_lex, "BERTScore": s_sem}
    return result, skipped


@app.post("/validation/analyze-ranking", tags=["validation"],
          summary="Ранжирование: согласие экспертов (W) и согласованность порядка")
def validation_analyze_ranking(req: RankingAnalyzeRequest) -> dict:
    """Насколько метрика воспроизводит экспертный порядок рефератов (§ 4.3.4).

    Автоматические оценки кандидатов TSM считает сам из сохранённых метрик +
    профиль. Кандидаты без метрик исключаются из своего документа.
    """
    profile = _load_or_404(req.profile_id)
    all_ids = [c.abstract_id for d in req.documents for c in d.candidates]
    try:
        auto_by_abstract, skipped = _auto_for_abstracts(profile, all_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    documents = []
    for doc in req.documents:
        cands = [{"cand_id": c.cand_id,
                  "auto": auto_by_abstract.get(c.abstract_id) or {}}
                 for c in doc.candidates]
        documents.append({
            "item_id": doc.item_id, "candidates": cands,
            "rankings": [r.model_dump() for r in doc.rankings]})

    result = validation.ranking_analyze(
        documents, method=req.method, n_boot=req.bootstrap, seed=req.seed)
    result["profile_id"] = req.profile_id
    result["candidates_without_metrics"] = skipped
    if skipped:
        result["notes"].append(
            f"У {skipped} рефератов нет сохранённых метрик — они исключены "
            "из своих наборов.")
    return result


@app.post("/validation/analyze", tags=["validation"],
          summary="Экспертная валидация: согласие экспертов и согласованность метрик")
def validation_analyze(req: ValidationRequest) -> dict:
    """Три таблицы § 4.3.4 по присланной выборке и экспертным оценкам.

    Автоматические оценки TSM собирает сам: берёт сохранённые базовые метрики
    из `similarity_metrics` и нормализует их профилем — повторно считать
    BERTScore не нужно. Позиции без сохранённых метрик в корреляции не входят
    (их число видно в поле `n` каждой ячейки).
    """
    profile = _load_or_404(req.profile_id)
    try:
        auto_by_abstract, skipped = _auto_for_abstracts(
            profile, [i.abstract_id for i in req.items])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except service.ProfileNotCalibrated as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    items = [{"item_id": item.item_id, "role": item.role,
              "class": item.diag_class,
              "auto": auto_by_abstract.get(item.abstract_id) or {}}
             for item in req.items]

    experts = req.experts or sorted({r.expert for r in req.ratings})
    result = validation.analyze(
        items, [r.model_dump() for r in req.ratings], experts, req.defect_map,
        scope=req.scope, method=req.method, vote=req.vote,
        n_boot=req.bootstrap, seed=req.seed)
    result["profile_id"] = req.profile_id
    result["items_without_metrics"] = skipped
    if skipped:
        result["notes"].append(
            f"У {skipped} позиций нет сохранённых метрик — они исключены из "
            "корреляций (прогоните диагностику для этих рефератов).")
    return result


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
