"""Автономная страница KWE (Ф4.3): извлечение ключевых терминов отдельно от
сквозного конвейера. По аналогии с дашбордом TSM, KWE доступен как отдельный
сервис на своём порту — здесь страница-форма (прямой вызов KWE /extract) плюс
опциональный iframe на KWE-GUI (если задан KWE_GUI_URL)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.services import kwe_client

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/kwe", response_class=HTMLResponse)
async def kwe_page(request: Request):
    healthy = await kwe_client.health()
    return templates.TemplateResponse(
        "kwe.html",
        {
            "request": request,
            "kwe_healthy": healthy,
            "kwe_gui_url": getattr(settings, "kwe_gui_url", ""),
            "result": None,
            "text": "",
            "top_k": 30,
        },
    )


@router.post("/kwe", response_class=HTMLResponse)
async def kwe_extract(
    request: Request,
    text: str = Form(""),
    top_k: int = Form(30),
):
    result: dict[str, Any] | None = None
    error: str | None = None
    if text.strip():
        try:
            result = await kwe_client.extract(text, int(top_k), {})
        except Exception as e:  # noqa: BLE001
            error = str(e)
    healthy = await kwe_client.health()
    return templates.TemplateResponse(
        "kwe.html",
        {
            "request": request,
            "kwe_healthy": healthy,
            "kwe_gui_url": getattr(settings, "kwe_gui_url", ""),
            "result": result,
            "error": error,
            "text": text,
            "top_k": top_k,
        },
    )
