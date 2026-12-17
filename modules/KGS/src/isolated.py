"""HTTP adapter for the same isolated protocols as the CLI. No DB writes."""
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .accounting import BudgetExceeded, GenerationError
from .api_task import ApiTask, Series, run_api_task
from .comparison import run_comparison
from .modes import default_theta, resolve_run_config
from .pilot import Smoke
from .schemas import IterateRequest
from .selection import Strategy
from .tsm_client import DummyTSMClient


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    backend: Literal["dummy", "ollama", "openrouter"]
    model: str = Field(min_length=1, pattern=r"\S")
    selection_strategy: Strategy = "R0"
    seed: int = 2026
    repeat: int = Field(default=0, ge=0)


class Compare(Options):
    original_text: str = Field(min_length=1, pattern=r"\S")
    profile_id: str = Field(min_length=1, pattern=r"\S")
    expected_encoder: str | None = None
    expected_revision: str | None = None
    target_words: int | None = Field(default=None, ge=50)
    budget: Literal[2, 3, 5] = 5


class GenerateJson(Options):
    task: ApiTask
    budget: int = Field(default=3, ge=1, le=3)


class Plan(Options):
    budget: int = Field(ge=1, le=3)


class CheckTasks(BaseModel):
    options: Plan | None = None
    model_config = ConfigDict(extra="forbid")
    tasks: list[ApiTask] = Field(min_length=1, max_length=50)


def isolated_router(generators, tsm):
    router = APIRouter(prefix="/isolated", tags=["isolated"])

    def generator(req):
        if generators.resolve_backend(req.backend) != req.backend:
            raise HTTPException(422, "KGS работает в режиме заглушки. Выберите запуск без модели.")
        return generators.ensure("dummy" if req.backend == "dummy" else req.model, req.backend)

    @router.post("/compare", summary="Сравнить E3*, BON и RAND на одном документе")
    def compare(req: Compare):
        if req.backend != "dummy" and not req.expected_revision:
            raise HTTPException(422, "Зафиксируйте ревизию TSM для всей серии")
        theta = default_theta().model_copy(update={"fmt": "FMT_NONE", "target_words": req.target_words})
        run = resolve_run_config(IterateRequest(
            original_text=req.original_text, profile_id=req.profile_id, expected_encoder=req.expected_encoder,
            expected_revision=req.expected_revision, mode="E3", theta0=theta, t_max=5, think=False, num_ctx=8192,
            seed=req.seed, repeat=req.repeat, selection_strategy=req.selection_strategy))
        try:
            client = DummyTSMClient() if req.backend == "dummy" else tsm
            result = run_comparison(generator(req), client, run, budget=req.budget)
            result["diagnostic_backend"] = "dummy" if isinstance(client, DummyTSMClient) else "tsm"
            return result
        except BudgetExceeded as exc:
            raise HTTPException(422, str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(502, str(exc)) from exc

    @router.post("/validate", summary="Проверить открытые задания без генерации")
    def validate(req: CheckTasks):
        if len({t.id for t in req.tasks}) != len(req.tasks):
            raise HTTPException(422, "Идентификаторы заданий должны быть уникальны")
        result = {"tasks": len(req.tasks)}
        if opts := req.options:
            backend, model = ((Smoke.backend, Smoke.id) if opts.backend == "dummy"
                              else (opts.backend, opts.model))
            result["manifest"] = Series.plan(req.tasks, backend, model, opts.selection_strategy,
                                             opts.seed, opts.repeat, opts.budget).model_dump()
        return result

    @router.post("/json", summary="Сформировать JSON по открытому заданию API")
    def generate(req: GenerateJson):
        try:
            gen = Smoke() if req.backend == "dummy" else generator(req)
            return run_api_task(gen, req.task, budget=req.budget, seed=req.seed,
                                repeat=req.repeat, strategy=req.selection_strategy)
        except BudgetExceeded as exc:
            raise HTTPException(422, str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(502, str(exc)) from exc

    return router
