"""Роуты для запуска задач и отображения результата."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Form, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.services import kgs_client, pipeline


async def _list_calibration_names() -> list[str]:
    try:
        resp = await kgs_client.list_calibrations()
        return [
            it["name"] for it in resp.get("items", [])
            if it.get("kind") == "calibration"
        ]
    except Exception:  # noqa: BLE001
        return []

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/task/new", response_class=HTMLResponse)
async def new_task_page(request: Request):
    models_info: dict[str, Any] = {"current": "?", "available": []}
    try:
        models_info = await kgs_client.list_models()
    except Exception as e:  # noqa: BLE001
        models_info["error"] = str(e)

    calibrations = await _list_calibration_names()

    return templates.TemplateResponse(
        "task_new.html",
        {"request": request, "models": models_info, "calibrations": calibrations},
    )


def _to_float(v: str | None, default: float) -> float:
    try:
        return float(v) if v not in (None, "") else default
    except ValueError:
        return default


def _to_int(v: str | None, default: int) -> int:
    try:
        return int(v) if v not in (None, "") else default
    except ValueError:
        return default


def _to_bool(v: str | None) -> bool:
    return v in ("on", "true", "1", "yes")


@router.post("/task/new")
async def create_new_task(
    request: Request,
    title: str = Form(""),
    text: str = Form(""),
    text_file: UploadFile | None = File(None),
    clean_text: str | None = Form(None),
    # KWE
    kwe_top_k: int = Form(30),
    kwe_method_label: str = Form("KWE-default"),
    kwe_score_threshold: str = Form(""),
    use_c_value: str | None = Form(None),
    use_dependency: str | None = Form(None),
    use_textrank: str | None = Form(None),
    use_semantic_merging: str | None = Form(None),
    # KGS
    kgs_model: str = Form(""),
    kgs_use_keywords: str | None = Form(None),
    kgs_temperature: str = Form(""),
    kgs_top_p: str = Form(""),
    kgs_max_new_tokens: str = Form(""),
    kgs_min_new_tokens: str = Form(""),
    kgs_max_seq_len: str = Form(""),
    kgs_system_prompt_base: str = Form(""),
    kgs_system_prompt_keywords_addendum: str = Form(""),
    # Режим: 'single' (E2/E3) | 'iterative' (E4)
    kgs_mode: str = Form("single"),
    iter_calibration: str = Form(""),
    iter_t_max: int = Form(5),
    iter_stagnation_window: int = Form(3),
    iter_stagnation_eps: str = Form("0.01"),
    iter_theta_instruction: str = Form(""),
    iter_theta_format: str = Form(""),
    iter_theta_k: str = Form(""),
    iter_theta_temperature: str = Form(""),
    iter_theta_target_words: str = Form(""),
    # TSM
    compute_metrics: str | None = Form("on"),
    use_bertscore: str | None = Form(None),
    bertscore_device: str = Form("cpu"),
):
    # Если приложен файл — берём его, иначе берём текст из поля
    if text_file is not None and text_file.filename:
        try:
            content = await text_file.read()
            text = content.decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Не удалось прочитать файл: {e}")

    if not text.strip():
        raise HTTPException(400, "Текст пуст")

    # Опциональная смена модели KGS
    if kgs_model.strip():
        try:
            await kgs_client.load_model(kgs_model.strip())
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"KGS load_model failed: {e}")

    kwe_overrides: dict[str, Any] = {
        "use_c_value": _to_bool(use_c_value),
        "use_dependency_parsing": _to_bool(use_dependency),
        "use_textrank": _to_bool(use_textrank),
        "use_semantic_merging": _to_bool(use_semantic_merging),
    }
    if kwe_score_threshold:
        kwe_overrides["score_threshold"] = _to_float(kwe_score_threshold, 0.1)

    kgs_gen: dict[str, Any] = {}
    if kgs_temperature:
        kgs_gen["temperature"] = _to_float(kgs_temperature, 0.3)
    if kgs_top_p:
        kgs_gen["top_p"] = _to_float(kgs_top_p, 0.9)
    if kgs_max_new_tokens:
        kgs_gen["max_new_tokens"] = _to_int(kgs_max_new_tokens, 800)
    if kgs_min_new_tokens:
        kgs_gen["min_new_tokens"] = _to_int(kgs_min_new_tokens, 50)
    # Модельный override (max_seq_len) уезжает отдельным каналом
    kgs_model_overrides: dict[str, Any] = {}
    if kgs_max_seq_len:
        kgs_model_overrides["max_seq_len"] = _to_int(kgs_max_seq_len, 32768)

    # Сборка theta_0 для итеративного режима (только непустые поля)
    theta_0: dict[str, Any] | None = None
    if kgs_mode == "iterative":
        t0: dict[str, Any] = {}
        if iter_theta_instruction.strip():
            t0["instruction"] = iter_theta_instruction.strip()
        if iter_theta_format.strip():
            t0["format"] = iter_theta_format.strip()
        if iter_theta_k.strip():
            try: t0["k"] = int(iter_theta_k)
            except ValueError: pass
        if iter_theta_temperature.strip():
            try: t0["temperature"] = float(iter_theta_temperature)
            except ValueError: pass
        if iter_theta_target_words.strip():
            try: t0["target_words"] = int(iter_theta_target_words)
            except ValueError: pass
        theta_0 = t0 or None

    if kgs_mode == "iterative" and not iter_calibration.strip():
        raise HTTPException(400, "Для итеративного режима укажите файл калибровки")

    params = pipeline.TaskParams(
        title=title,
        text=text,
        clean_text=_to_bool(clean_text),
        kwe_method_label=kwe_method_label,
        kwe_top_k=kwe_top_k,
        kwe_overrides=kwe_overrides,
        kgs_model=kgs_model.strip() or None,
        kgs_use_keywords=_to_bool(kgs_use_keywords),
        kgs_generation_overrides=kgs_gen,
        kgs_model_overrides=kgs_model_overrides,
        kgs_system_prompt_base=kgs_system_prompt_base.strip() or None,
        kgs_system_prompt_keywords_addendum=kgs_system_prompt_keywords_addendum.strip() or None,
        kgs_mode=kgs_mode if kgs_mode in ("single", "iterative") else "single",
        iter_calibration=iter_calibration.strip() or None,
        iter_t_max=int(iter_t_max),
        iter_stagnation_window=int(iter_stagnation_window),
        iter_stagnation_eps=_to_float(iter_stagnation_eps, 0.01),
        iter_theta_0=theta_0,
        compute_metrics=_to_bool(compute_metrics),
        use_bertscore=_to_bool(use_bertscore),
        bertscore_device=bertscore_device or "cpu",
    )

    task = pipeline.create_task(params)
    asyncio.create_task(pipeline.run_task(task.id, params))
    return RedirectResponse(url=f"/task/{task.id}", status_code=303)


@router.get("/task/{task_id}", response_class=HTMLResponse)
async def task_view(task_id: str, request: Request):
    task = pipeline.get_task(task_id)
    if task is None:
        raise HTTPException(404, "Задача не найдена")
    return templates.TemplateResponse(
        "task_result.html",
        {"request": request, "task": task},
    )


@router.get("/task/{task_id}/status", response_class=HTMLResponse)
async def task_status(task_id: str, request: Request):
    """HTMX-эндпоинт для поллинга прогресса."""
    task = pipeline.get_task(task_id)
    if task is None:
        raise HTTPException(404, "Задача не найдена")
    return templates.TemplateResponse(
        "partials/task_status.html",
        {"request": request, "task": task},
    )


@router.get("/task/{task_id}/json")
async def task_json(task_id: str):
    task = pipeline.get_task(task_id)
    if task is None:
        raise HTTPException(404, "Задача не найдена")
    return JSONResponse(task.to_dict())
