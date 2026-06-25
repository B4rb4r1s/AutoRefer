"""Просмотр истории прогонов и удаление записей."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.services import db, pipeline

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("/history", response_class=HTMLResponse)
async def history_page(request: Request):
    publications: list[dict] = []
    db_error: str | None = None
    if db.is_available():
        try:
            publications = db.list_recent_publications(limit=200)
        except Exception as e:  # noqa: BLE001
            db_error = str(e)

    return templates.TemplateResponse(
        "history.html",
        {
            "request": request,
            "publications": publications,
            "db_error": db_error,
            "tasks": pipeline.list_tasks(),
        },
    )


@router.post("/history/delete/{pub_id}")
async def delete_one(pub_id: int):
    if not db.is_available():
        raise HTTPException(503, "БД недоступна")
    try:
        db.delete_publication(pub_id)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Не удалось удалить: {e}")
    return RedirectResponse(url="/history", status_code=303)


@router.post("/history/delete_all")
async def delete_all():
    if not db.is_available():
        raise HTTPException(503, "БД недоступна")
    try:
        n = db.delete_all_portal_publications(tag="portal")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Не удалось удалить: {e}")
    return RedirectResponse(url=f"/history?deleted={n}", status_code=303)
