"""Роуты раздела «Эксперименты» (Фаза 4): настройка факторов/пресетов,
запуск факторного раннера, мониторинг прогресса, история прогонов."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.services import experiments as exp
from app.services import kgs_client

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


async def _model_options() -> tuple[list[dict], str | None]:
    """Список моделей для выпадашки: available (whitelist) с пометкой «в кэше»."""
    try:
        info = await kgs_client.list_models()
    except Exception:  # noqa: BLE001
        return [], None
    cached = set(info.get("cached") or [])
    available = info.get("available") or []
    # current и кэш могут содержать модели вне whitelist — добавим их тоже.
    extra = [m for m in ([info.get("current")] + list(cached)) if m and m not in available]
    options = [{"name": m, "cached": m in cached} for m in available + extra]
    return options, info.get("current")


def _split(raw: str) -> list[str]:
    """Разбивает текст по запятым/переводам строк в список непустых значений."""
    parts: list[str] = []
    for chunk in raw.replace("\n", ",").split(","):
        c = chunk.strip()
        if c:
            parts.append(c)
    return parts


@router.get("/experiments", response_class=HTMLResponse)
async def experiments_page(request: Request):
    ok, err = exp.runner_available()
    model_options, current_model = await _model_options()
    return templates.TemplateResponse(
        "experiments.html",
        {
            "request": request,
            "runner_ok": ok,
            "runner_err": err,
            "modes": exp.available_modes(),
            "model_options": model_options,
            "current_model": current_model,
            "jobs": exp.list_jobs(),
            "history": exp.list_history(),
            "results_dir": str(exp.RESULTS_DIR),
        },
    )


@router.post("/experiments/run")
async def experiments_run(
    request: Request,
    name: str = Form("experiment"),
    modes: list[str] = Form(default=[]),
    models: list[str] = Form(default=[]),
    models_custom: str = Form(""),
    keyword_sources: str = Form(""),
    corpus_limit: str = Form(""),
    t_max: int = Form(5),
    seed: int = Form(42),
    calibration_profile_id: str = Form("calib_480_q.json"),
    dummy: str | None = Form(None),
    force: str | None = Form(None),
):
    ok, err = exp.runner_available()
    if not ok:
        raise HTTPException(503, f"Движок экспериментов недоступен: {err}")
    if not modes:
        raise HTTPException(400, "Выберите хотя бы один режим E1–E5")

    models_list = [m.strip() for m in models if m.strip()] + _split(models_custom)
    if not models_list:
        models_list = ["dummy/echo"]
    ks_list = _split(keyword_sources) or ["kwe"]
    try:
        limit = int(corpus_limit) if corpus_limit.strip() else None
    except ValueError:
        limit = None

    manifest_data = {
        "name": name or "experiment",
        "modes": modes,
        "models": models_list,
        "keyword_sources": ks_list,
        "t_max": int(t_max),
        "seed": int(seed),
        "calibration_profile_id": calibration_profile_id.strip() or None,
        "dummy": dummy in ("on", "true", "1", "yes"),
    }

    job = exp.create_job(manifest_data)
    asyncio.create_task(exp.run_job(
        job.id, limit_docs=limit, force=force in ("on", "true", "1", "yes"),
    ))
    return RedirectResponse(url=f"/experiments/{job.id}", status_code=303)


@router.get("/experiments/{job_id}", response_class=HTMLResponse)
async def experiment_job_page(job_id: str, request: Request):
    job = exp.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Прогон не найден")
    return templates.TemplateResponse(
        "experiment_job.html", {"request": request, "job": job},
    )


@router.get("/experiments/{job_id}/status", response_class=HTMLResponse)
async def experiment_job_status(job_id: str, request: Request):
    job = exp.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Прогон не найден")
    return templates.TemplateResponse(
        "partials/experiment_status.html", {"request": request, "job": job},
    )
