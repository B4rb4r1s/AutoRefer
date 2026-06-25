"""Стартовая страница и dashboard-iframe."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.services import db, kgs_client, kwe_client, tsm_metrics

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    kwe_ok = await kwe_client.health()
    kgs_status = await kgs_client.health()

    recent: list[dict] = []
    if db.is_available():
        try:
            recent = db.list_recent_publications(limit=10)
        except Exception:
            recent = []

    return templates.TemplateResponse(
        "home.html",
        {
            "request": request,
            "kwe_ok": kwe_ok,
            "kgs_status": kgs_status,
            "tsm_ok": tsm_metrics.is_available(),
            "db_ok": db.is_available(),
            "recent": recent,
            "settings": settings,
        },
    )


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    import httpx

    tsm_ok = False
    tsm_error: str | None = None
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            # health-check идёт по внутреннему адресу (из docker-сети)
            r = await client.get(settings.tsm_url_internal, follow_redirects=True)
            tsm_ok = r.status_code < 500
    except httpx.HTTPError as e:
        tsm_error = str(e)

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "tsm_url": settings.tsm_url,
            "tsm_ok": tsm_ok,
            "tsm_error": tsm_error,
        },
    )
