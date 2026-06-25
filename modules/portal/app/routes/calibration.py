"""Страницы калибровки и редактирования промптов диагнозов (Этап 2)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.services import kgs_client

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


# ─────────────────────────────────────────────────────────────────────
# Калибровка
# ─────────────────────────────────────────────────────────────────────
@router.get("/calibration", response_class=HTMLResponse)
async def calibration_list(request: Request):
    items: list[dict[str, Any]] = []
    error: str | None = None
    try:
        resp = await kgs_client.list_calibrations()
        items = resp.get("items", [])
    except Exception as e:  # noqa: BLE001
        error = str(e)
    return templates.TemplateResponse(
        "calibration_list.html",
        {"request": request, "items": items, "error": error},
    )


@router.get("/calibration/view/{name}", response_class=HTMLResponse)
async def calibration_view(name: str, request: Request):
    try:
        resp = await kgs_client.get_calibration(name)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(404, f"Не удалось загрузить: {e}")
    return templates.TemplateResponse(
        "calibration_view.html",
        {"request": request, "name": name, "data": resp.get("data", {})},
    )


@router.get("/calibration/run", response_class=HTMLResponse)
async def calibration_run_form(request: Request):
    return templates.TemplateResponse(
        "calibration_run.html",
        {"request": request},
    )


def _to_int_opt(v: str | None) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except ValueError:
        return None


@router.post("/calibration/run")
async def calibration_run_start(
    output_name: str = Form("calib_portal.json"),
    source: str = Form(""),
    tag: str = Form(""),
    n: str = Form(""),
    kfold: str = Form(""),
    bootstrap: str = Form(""),
    from_db: str | None = Form("on"),
    lex_mode: str = Form("rougeL"),
    rouge_measure: str = Form("p"),
    compression_unit: str = Form("chars"),
    lemmatize: str | None = Form("on"),
    classification_mode: str = Form("tau_zscore"),
    classification_alpha: str = Form("10.0"),
    outlier_tau: str = Form("3.0"),
    extra_set: str = Form(""),
):
    payload: dict[str, Any] = {
        "output_name": output_name.strip() or "calib_portal.json",
        "source": source.strip() or None,
        "tag": tag.strip() or None,
        "n": _to_int_opt(n),
        "kfold": _to_int_opt(kfold),
        "bootstrap": _to_int_opt(bootstrap),
        "from_db": from_db == "on",
        "lex_mode": lex_mode,
        "rouge_measure": rouge_measure,
        "compression_unit": compression_unit,
        "lemmatize": lemmatize == "on",
        "classification_mode": classification_mode,
        "classification_alpha": float(classification_alpha or 10.0),
        "outlier_tau": float(outlier_tau or 0.0),
        "extra_set": [s for s in (x.strip() for x in extra_set.split()) if s],
    }
    try:
        resp = await kgs_client.start_calibration(payload)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"KGS start_calibration failed: {e}")
    return RedirectResponse(url=f"/calibration/job/{resp['job_id']}", status_code=303)


@router.get("/calibration/job/{job_id}", response_class=HTMLResponse)
async def calibration_job_page(job_id: str, request: Request):
    return templates.TemplateResponse(
        "calibration_job.html",
        {"request": request, "job_id": job_id},
    )


@router.get("/calibration/job/{job_id}/status", response_class=HTMLResponse)
async def calibration_job_status_partial(job_id: str, request: Request):
    """HTMX-партиал для поллинга прогресса."""
    try:
        status = await kgs_client.calibration_job_status(job_id, tail=200)
    except Exception as e:  # noqa: BLE001
        return templates.TemplateResponse(
            "partials/calibration_job_status.html",
            {"request": request, "status": None, "error": str(e), "job_id": job_id},
        )
    return templates.TemplateResponse(
        "partials/calibration_job_status.html",
        {"request": request, "status": status, "error": None, "job_id": job_id},
    )


# ─────────────────────────────────────────────────────────────────────
# Редактор промптов диагнозов
# ─────────────────────────────────────────────────────────────────────
@router.get("/settings/prompts", response_class=HTMLResponse)
async def prompts_page(request: Request):
    error: str | None = None
    data: dict[str, Any] = {}
    try:
        data = await kgs_client.get_prompts()
    except Exception as e:  # noqa: BLE001
        error = str(e)
    return templates.TemplateResponse(
        "prompts.html",
        {"request": request, "data": data, "error": error},
    )


@router.post("/settings/prompts")
async def prompts_save(request: Request):
    """Сохранить overrides (поля формы — INSTR_* и INSTR_*_target_words).

    Только непустые значения попадают в overrides; пустые игнорируются
    (значит «оставить штатный текст / штатную длину»).
    """
    form = await request.form()
    instructions: dict[str, str] = {}
    target_words: dict[str, int] = {}
    for key in ("INSTR_NEUTRAL", "INSTR_TERMS", "INSTR_PARAPHRASE",
                "INSTR_PRESERVE", "INSTR_CONCISE", "INSTR_EXPAND"):
        val = form.get(key)
        if isinstance(val, str) and val.strip():
            instructions[key] = val
        tw_val = form.get(f"{key}_target_words")
        if isinstance(tw_val, str) and tw_val.strip():
            try:
                target_words[key] = int(tw_val)
            except ValueError:
                pass
    try:
        await kgs_client.put_prompts(instructions=instructions, target_words=target_words)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Не удалось сохранить: {e}")
    return RedirectResponse(url="/settings/prompts?saved=1", status_code=303)
