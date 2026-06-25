#!/usr/bin/env python3
"""Экспорт OpenAPI-спецификаций сервисов в docs/api/ (Фаза 1).

KWE/KGS целиком не импортируются локально (нужны stanza/torch), поэтому их
спецификации строятся из contract-приложений на shared-моделях — это даёт
валидный и точный по контракту OpenAPI без тяжёлых зависимостей. Реальные
сервисы на сервере отдают тот же контракт через GET /openapi.json и /docs.

Portal импортируется по-настоящему (fastapi+jinja2+httpx), если окружение
позволяет; иначе шаг пропускается с пометкой.

Запуск:  ./.auref/bin/python scripts/export_openapi.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fastapi import FastAPI  # noqa: E402

from shared import CONTRACTS_VERSION  # noqa: E402
from shared.contracts import kgs as K  # noqa: E402
from shared.contracts import kwe as W  # noqa: E402

OUT = REPO / "docs" / "api"
OUT.mkdir(parents=True, exist_ok=True)


def _dump(app: FastAPI, name: str) -> None:
    spec = app.openapi()
    path = OUT / f"{name}.openapi.json"
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    n_paths = len(spec.get("paths", {}))
    print(f"  [ok] {name}: {n_paths} путей → {path.relative_to(REPO)}")


# ── KWE contract app ─────────────────────────────────────────────────────────
def build_kwe() -> FastAPI:
    app = FastAPI(title="KWE — Keyword Extraction API (contract)", version=CONTRACTS_VERSION)

    @app.get("/health", response_model=W.HealthResponse)
    async def health(): ...  # noqa: E704

    @app.post("/extract", response_model=W.ExtractionOutput)
    async def extract(req: W.ExtractRequest): ...  # noqa: E704

    @app.post("/bulk")
    async def bulk(reqs: list[W.ExtractRequest]): ...  # noqa: E704

    @app.get("/config")
    async def config(): ...  # noqa: E704

    return app


# ── KGS contract app ─────────────────────────────────────────────────────────
def build_kgs() -> FastAPI:
    app = FastAPI(title="KGS — Keyword-Guided Summarization API (contract)",
                  version=CONTRACTS_VERSION)

    @app.get("/health", response_model=K.HealthResponse)
    async def health(): ...  # noqa: E704

    @app.get("/models", response_model=K.ModelsResponse)
    async def models(): ...  # noqa: E704

    @app.post("/load_model")
    async def load_model(req: K.LoadModelRequest): ...  # noqa: E704

    @app.post("/summarize", response_model=K.SummarizeResponse)
    async def summarize(req: K.SummarizeRequest): ...  # noqa: E704

    @app.post("/iterate", response_model=K.IterateResponse)
    async def iterate(req: K.IterateRequest): ...  # noqa: E704

    @app.get("/prompts")
    async def prompts_get(): ...  # noqa: E704

    @app.put("/prompts")
    async def prompts_put(req: K.PromptsRequest): ...  # noqa: E704

    @app.get("/calibrations")
    async def calibrations(): ...  # noqa: E704

    return app


def try_portal() -> None:
    """Экспорт реального portal-app, если он импортируется в этом окружении."""
    portal_root = REPO / "modules" / "portal"
    sys.path.insert(0, str(portal_root))
    try:
        from app.main import app as portal_app  # type: ignore
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] portal: не импортируется локально ({type(e).__name__}: {e})")
        return
    _dump(portal_app, "portal")


def main() -> int:
    print(f"Экспорт OpenAPI (contracts v{CONTRACTS_VERSION}) → {OUT.relative_to(REPO)}")
    _dump(build_kwe(), "kwe")
    _dump(build_kgs(), "kgs")
    try_portal()
    print("Готово.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
