"""FastAPI entrypoint портала AutoRefer."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routes import calibration, experiments, history, home, kwe_page, tasks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)

app = FastAPI(
    title="AutoRefer Portal",
    description="Веб-портал автоматического реферирования (KWE + KGS + TSM)",
    version=settings.portal_version,
)

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

app.include_router(home.router)
app.include_router(tasks.router)
app.include_router(history.router)
app.include_router(calibration.router)
app.include_router(experiments.router)
app.include_router(kwe_page.router)


@app.get("/api/health")
async def api_health():
    return {"status": "ok", "version": settings.portal_version}
