"""api.py — FastAPI-сервис KGS (бриф §6). Ф5: сборка эндпоинтов.

Простые синхронные эндпоинты. `/summarize` (однопроходное) и `/iterate`
(итерационное) связывают шаблон → генератор → TSM `/diagnose` → цикл;
`/load_model` грузит модель через сервис. `/health`, `/models`, `/registries` —
служебные. Swagger (`/docs`) и `openapi.json` — рабочие.

KGS не содержит математики метрики/калибровки — за z/class/Q ходит в TSM.
Финальный r* пишется в `abstracts` (при publication_id), полная траектория H —
в JSON-файл `runs/`. Метрики r* пишет TSM (повторный /diagnose с обоими id).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from . import db
from .config import settings
from .generator import GenerationError, GeneratorService
from .loop import run_loop
from .modes import ResolvedRun, default_theta, resolve_run_config
from .policy import clamp_theta
from .registries import FORMAT_IDS, INSTRUCTION_IDS
from .schemas import (
    DepsResponse,
    HealthResponse,
    IterateRequest,
    IterateResponse,
    LoadModelRequest,
    LoadModelResponse,
    ModelInfo,
    ModelsResponse,
    RegistriesResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from .tsm_client import TSMError, build_tsm_client

app = FastAPI(
    title="KGS — итерационное реферирование локальной LLM",
    version="0.2.0-phase8",
    description=(
        "Реферирование научных текстов локальной моделью с диагностической "
        "обратной связью от TSM (/diagnose — единственный источник метрики). "
        "Единый цикл на все режимы E1–E5 (пресеты поверх трёх флагов), "
        "best-so-far, T_max=5. Термины K передаёт portal."
    ),
)

# Сервис моделей (ленивая загрузка) и клиент TSM — единые на процесс.
_gen_service = GeneratorService(settings)
_tsm_client = build_tsm_client(settings)

_WEB_DIR = Path(__file__).resolve().parents[1] / "web"


@app.get("/", include_in_schema=False)
def index():
    """Минимальный web-интерфейс (бриф §8): ввод текста → реферат + траектория."""
    return FileResponse(_WEB_DIR / "index.html", media_type="text/html")


# ── Служебные эндпоинты ──────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        backend=_gen_service.default_backend,
        model=_gen_service.default_model,
        dummy=settings.dummy,
        tsm_url=settings.tsm_url,
        db="configured" if settings.db_dsn else "unset",
    )


def _probe(base_url: str) -> bool:
    """Доступен ли сервис (GET {base_url}/health, короткий таймаут)."""
    try:
        return httpx.get(f"{base_url.rstrip('/')}/health",
                         timeout=settings.deps_timeout_s).status_code == 200
    except httpx.HTTPError:
        return False


@app.get("/deps", response_model=DepsResponse, tags=["service"])
def deps() -> DepsResponse:
    """Доступность связанных сервисов для гейтинга полей в UI (Ф8).

    tsm_ok=True при dummy-TSM ИЛИ живом TSM. KWE probe — только если задан
    KWE_URL (KGS функционально KWE не зовёт).
    """
    tsm_ok = settings.tsm_dummy or _probe(settings.tsm_url)
    kwe_ok = _probe(settings.kwe_url) if settings.kwe_url else None
    return DepsResponse(
        tsm_url=settings.tsm_url,
        tsm_ok=tsm_ok,
        tsm_mode="dummy" if settings.tsm_dummy else "live",
        kwe_url=settings.kwe_url,
        kwe_ok=kwe_ok,
        backends=_gen_service.known_backends(),
        default_backend=_gen_service.default_backend,
        dummy=settings.dummy,
    )


@app.get("/models", response_model=ModelsResponse, tags=["models"])
def get_models(backend: Optional[str] = Query(None)) -> ModelsResponse:
    try:
        b = _gen_service.resolve_backend(backend)
        models = _gen_service.list(b)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return ModelsResponse(
        default=_gen_service.default_model_for(b),
        models=[ModelInfo(**m) for m in models],
    )


@app.get("/registries", response_model=RegistriesResponse, tags=["registries"])
def get_registries() -> RegistriesResponse:
    """Реестры инструкций (6) и форматов (6) — для выбора ι/f в UI/портале."""
    return RegistriesResponse(
        instructions=list(INSTRUCTION_IDS),
        formats=list(FORMAT_IDS),
    )


@app.post("/load_model", response_model=LoadModelResponse, tags=["models"])
def load_model(req: LoadModelRequest) -> LoadModelResponse:
    try:
        gen = _gen_service.load(req.model, req.backend)
    except ValueError as exc:  # неизвестный backend
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — загрузка весов может упасть по-разному
        raise HTTPException(502, f"Не удалось загрузить модель {req.model!r}: {exc}")
    return LoadModelResponse(status="ok", model=gen.id, backend=gen.backend)


# ── Реферирование ────────────────────────────────────────────────────────
def _run(generator, run: ResolvedRun) -> IterateResponse:
    """Прогон цикла с маппингом ошибок генератора/TSM в 502."""
    try:
        return run_loop(generator, _tsm_client, run, settings)
    except GenerationError as exc:
        raise HTTPException(502, f"Генератор: {exc}") from exc
    except TSMError as exc:
        raise HTTPException(502, f"TSM: {exc}") from exc


def _keywords_config(run: ResolvedRun, resp: IterateResponse, generator) -> dict:
    """Конфигурация реферата r* для abstracts.keywords_config (бриф §7)."""
    best = resp.trajectory[resp.best_iteration]
    return {
        "theta": best.theta.model_dump(),
        "keywords": run.keywords if run.use_keywords else [],
        "q": resp.best_q,
        "class": best.diag_class,
        "stop_reason": resp.stop_reason,
        "profile_id": run.profile_id,
        "backend": getattr(generator, "backend", None),
        "model": getattr(generator, "id", None),
        "resolved": resp.resolved,
    }


def _persist_best(run: ResolvedRun, resp: IterateResponse, generator) -> Optional[int]:
    """Записать r* в abstracts (если задан publication_id и настроена БД).

    Метрики r* пишет TSM: повторный /diagnose с обоими id (best-effort).
    """
    writer = db.get_writer(settings.db_dsn)
    if writer is None or run.publication_id is None:
        return None
    model_name = getattr(generator, "id", None) or _gen_service.default_model
    abstract_id = writer.write_best(
        run.publication_id, model_name, resp.best_summary,
        _keywords_config(run, resp, generator),
    )
    # Метрики r* пишет TSM — только для диагностируемых прогонов (lang=ru).
    # Для lang=en диагноза нет (метрика русская), TSM не зовём.
    if getattr(run, "diagnose", True) and run.profile_id:
        try:  # метрики r* → TSM (пишет при обоих id); падение не критично
            _tsm_client.diagnose(
                run.original_text, resp.best_summary, run.profile_id,
                publication_id=run.publication_id, abstract_id=abstract_id,
            )
        except TSMError:
            pass
    return abstract_id


def _require_profile_for_ru(lang: str, profile_id) -> None:
    """Диагностика (lang=ru) невозможна без калибровочного профиля TSM."""
    if lang == "ru" and not profile_id:
        raise HTTPException(422, "profile_id обязателен для lang=ru (диагностика TSM)")


@app.post("/summarize", response_model=SummarizeResponse, tags=["summarize"])
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    """Однопроходное реферирование (эквивалент одной итерации, бриф §6).

    ``lang=en`` — реферат на английском, однопроходно и БЕЗ диагноза TSM
    (класс/Q/z пусты); ключевые слова в EN-режиме не используются (KWE — только
    русский)."""
    _require_profile_for_ru(req.lang, req.profile_id)
    run = ResolvedRun(
        original_text=req.original_text,
        profile_id=req.profile_id,
        theta0=clamp_theta(req.theta) if req.theta else default_theta(settings),
        t_max=1,
        use_keywords=bool(req.keywords) and req.lang == "ru",
        use_feedback=False,
        revise=False,
        keywords=list(req.keywords),
        model_id=req.model,
        backend=req.backend,
        think=req.think,
        num_ctx=req.num_ctx,
        publication_id=req.publication_id,
        lang=req.lang,
        diagnose=(req.lang == "ru"),
    )
    generator = _gen_service.ensure(req.model, req.backend)
    resp = _run(generator, run)
    rec = resp.trajectory[0]
    abstract_id = _persist_best(run, resp, generator)
    return SummarizeResponse(
        summary=resp.best_summary,
        diag_class=rec.diag_class,
        q=rec.q,
        z=rec.z,
        model=getattr(generator, "id", "unknown"),
        abstract_id=abstract_id,
    )


@app.post("/iterate", response_model=IterateResponse, tags=["iterate"])
def iterate(req: IterateRequest) -> IterateResponse:
    """Итерационное реферирование: цикл, best-so-far, полная траектория (бриф §6).

    ``lang=en`` сводится к однопроходной генерации без диагноза (итерации без
    сигнала TSM не имеют смысла)."""
    _require_profile_for_ru(req.lang, req.profile_id)
    run = resolve_run_config(req, settings)
    generator = _gen_service.ensure(req.model, req.backend)
    resp = _run(generator, run)
    # Запись r* в БД (при publication_id) + экспорт траектории H в файл.
    resp.abstract_id = _persist_best(run, resp, generator)
    path = db.export_trajectory(resp.model_dump(by_alias=True), settings.runs_dir)
    resp.trajectory_file = str(path)
    return resp
