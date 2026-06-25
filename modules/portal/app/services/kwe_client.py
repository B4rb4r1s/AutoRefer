"""HTTP-клиент к сервису KWE (FastAPI на :8000)."""
from __future__ import annotations

from typing import Any

import httpx

from app.config import settings


async def health() -> bool:
    if settings.kwe_dummy:
        return True
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{settings.kwe_url}/health")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


async def extract(text: str, top_k: int, config_overrides: dict[str, Any] | None = None) -> dict:
    """Возвращает результат /extract как dict.

    Структура ответа KWE:
        {
            "doc_id": "...",
            "keywords": [{"normalized_surface_form": str, "score": float, ...}, ...],
            "processing_meta": {"total_candidates": int, "time_seconds": float},
        }
    """
    if settings.kwe_dummy:
        return _dummy_extract(text, top_k)

    overrides = dict(config_overrides or {})
    overrides["top_k"] = top_k
    payload = {"text": text, "config_overrides": overrides}

    async with httpx.AsyncClient(timeout=settings.kwe_timeout) as client:
        r = await client.post(f"{settings.kwe_url}/extract", json=payload)
        r.raise_for_status()
        return r.json()


def _dummy_extract(text: str, top_k: int) -> dict:
    """Простейшая заглушка: топ-N самых длинных уникальных слов с весом по длине."""
    seen: dict[str, int] = {}
    for tok in text.split():
        clean = "".join(ch for ch in tok.lower() if ch.isalpha())
        if len(clean) >= 5:
            seen[clean] = max(seen.get(clean, 0), len(clean))
    items = sorted(seen.items(), key=lambda x: -x[1])[:top_k]
    max_w = items[0][1] if items else 1
    return {
        "doc_id": "dummy",
        "keywords": [
            {
                "normalized_surface_form": w,
                "score": round(weight / max_w, 4),
                "features": {"tfidf": 0.0, "c_value": 0.0, "textrank": 0.0},
                "origin": ["dummy"],
            }
            for w, weight in items
        ],
        "processing_meta": {"total_candidates": len(items), "time_seconds": 0.0},
    }
