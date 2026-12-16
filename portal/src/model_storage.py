"""One background operation per service in the single-worker portal."""
from threading import Lock
from typing import Literal

import httpx
from fastapi import APIRouter, BackgroundTasks, Body, HTTPException

from .config import settings

router = APIRouter(prefix="/api/model-storage", tags=["reference"])
Service = Literal["kgs", "tsm"]
_jobs = {}
_lock = Lock()


def _url(service: Service):
    if getattr(settings, service + "_dummy"):
        raise HTTPException(503, f"{service.upper()} работает в режиме имитации")
    return getattr(settings, service + "_url").rstrip("/") + "/model-storage"


def _run(service, url, job):
    try:
        response = httpx.post(url, json={"name": job["name"], "action": job["action"]},
                              timeout=7200)
        if response.is_success:
            error = None
        else:
            detail = response.json().get("detail")
            error = detail if isinstance(detail, str) else "Проверьте название модели"
    except (httpx.HTTPError, ValueError, AttributeError):
        error = f"Нет ответа от {service.upper()}. Обновите список для проверки."
    with _lock:
        _jobs[service] = dict(job, running=False, error=error)


@router.post("/{service}", status_code=202)
def start(service: Service, background: BackgroundTasks,
          action: Literal["download", "delete"] = Body(),
          name: str = Body(min_length=1, max_length=200)):
    url = _url(service)
    with _lock:
        if _jobs.get(service, {}).get("running"):
            raise HTTPException(409, "Дождитесь завершения текущей операции")
        job = {"name": name, "action": action, "running": True}
        _jobs[service] = job
    background.add_task(_run, service, url, job)
    return job


@router.get("/{service}")
def inventory(service: Service):
    url = _url(service)
    with _lock:
        job = _jobs.get(service)
    try:
        data = httpx.get(url, timeout=10).raise_for_status().json()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 502 and service == "kgs":
            raise HTTPException(502, "Ollama недоступна. Проверьте OLLAMA_URL и сеть KGS.") from exc
        raise HTTPException(502, f"Ошибка {service.upper()} ({exc.response.status_code})") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, f"Нет ответа от {service.upper()}") from exc
    return {**data, "job": job}
