"""api.py — FastAPI-сервис KGS (бриф §6). Ф5: сборка эндпоинтов.

Простые синхронные эндпоинты. `/summarize` (однопроходное) и `/iterate`
(итерационное) связывают шаблон → генератор → TSM `/diagnose` → цикл;
`/load_model` грузит модель через сервис. `/health`, `/models`, `/registries` —
служебные. Swagger (`/docs`) и `openapi.json` — рабочие.

KGS не содержит математики метрики/калибровки — за z/class/Q ходит в TSM.
Финальный r* пишется в `abstracts` (при publication_id), полная траектория H —
в JSON-файл `runs/`. Метрики r* пишет TSM (повторный /diagnose с обоими id).
"""

from __future__ import annotations

from time import perf_counter
from pathlib import Path
from typing import Optional, Literal

import httpx
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from . import db
from .config import settings
from .generator import DEFAULT_OLLAMA_MODELS, GenerationError, GeneratorService
from .accounting import BudgetExceeded
from .isolated import isolated_router
from .loop import POLICY_VERSION, run_loop
from .modes import ResolvedRun, default_theta, resolve_run_config
from .policy import clamp_theta
from .registries import FORMAT_IDS, INSTRUCTION_IDS
from .schemas import (
    DepsResponse,
    ErrorResponse,
    HealthResponse,
    IterateRequest,
    IterateResponse,
    LoadModelRequest,
    LoadModelResponse,
    ModelInfo,
    ModelsResponse,
    RegistriesResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from .tsm_client import ProfileConflict, TSMError, build_tsm_client

TAGS_METADATA = [
    {"name": "service",
     "description": "Живость сервиса и доступность соседей. Используется "
                    "порталом для гейтинга операций в интерфейсе."},
    {"name": "summarize",
     "description": "Однопроходное реферирование: одна генерация, один "
                    "диагноз. Эквивалент первой итерации цикла."},
    {"name": "iterate",
     "description": "Итерационное реферирование: цикл «генерация → диагноз → "
                    "коррекция θ» с возвратом выбранного реферата и полной "
                    "траектории. Основной сценарий работы сервиса."},
    {"name": "models",
     "description": "Перечень и загрузка моделей генерации. Бэкенд и модель "
                    "выбираются на каждый запрос."},
    {"name": "registries",
     "description": "Справочники инструкций (ι) и форматов подачи терминов "
                    "(f) — допустимые значения полей θ."},
]

ERR_BAD_REQUEST_400 = {
    400: {"model": ErrorResponse,
          "description": "Неизвестный бэкенд генерации или недопустимое "
                         "значение параметра"}}
ERR_UPSTREAM_502 = {
    502: {"model": ErrorResponse,
          "description": "Отказ внешней зависимости: генератор не выдал "
                         "пригодный текст (пустой ответ, обрыв по длине, не "
                         "тот язык) либо недоступен TSM `/diagnose`"}}
ERR_CONTRACT_422 = {
    422: {"model": ErrorResponse,
          "description": "Нарушен контракт запроса: для `lang=ru` не передан "
                         "`profile_id`, либо θ вне допустимой области Θ"}}

app = FastAPI(
    title="KGS — итерационное реферирование языковой моделью",
    version="0.3.0",
    summary="Генерация рефератов научных статей с коррекцией по "
            "диагностической обратной связи от TSM",
    description=(
        "**Назначение.** Сервис порождает реферат научного текста языковой "
        "моделью и — в итерационном режиме — правит его, пока диагноз от TSM "
        "не станет удовлетворительным.\n\n"
        "**Как устроен цикл.** На каждом шаге строится промпт `T(d, K, θ)`, "
        "модель выдаёт реферат, TSM возвращает класс `c1…c7`, метрику `Q` и "
        "z-отклонения, после чего корректирующая политика `π` меняет "
        "параметры `θ` (число терминов, формат их подачи, инструкцию, "
        "температуру, целевую длину). Цикл останавливается при попадании в "
        "целевую зону `c1`, исчерпании `T_max` или отсутствии прогресса; "
        "возвращаются рекорд Q и выбранный реферат (R0 или R1).\n\n"
        "**Что нужно знать интегратору.**\n"
        "- **Математики метрики здесь нет.** Класс, Q и z приходят от TSM; "
        "KGS передаёт два текста и `profile_id`, а обратно получает диагноз.\n"
        "- **Ключевые термины KGS не извлекает** — готовый список `keywords` "
        "передаёт вызывающая сторона (в системе это Portal, зовущий KWE).\n"
        "- **Бэкенд и модель выбираются на запрос:** `transformers` (веса в "
        "образе), `ollama` (отдельный сервис), `openrouter` (облачный "
        "OpenAI-совместимый API), `dummy` (детерминированная заглушка). "
        "Бэкенд и квантование влияют на численные значения Q — это часть "
        "конфигурации эксперимента, а не шум.\n"
        "- **Язык.** `lang=ru` (по умолчанию) — полный цикл с диагнозом; "
        "`lang=en` — однопроходная генерация БЕЗ диагноза (метрика "
        "калибрована под русский), поля класса/Q/z в ответе пусты, "
        "`profile_id` не требуется, термины не используются.\n"
        "- **Побочные эффекты.** При переданном `publication_id` выбранный "
        "реферат пишется в таблицу `abstracts`, а полная траектория "
        "выгружается JSON-файлом в каталог `runs/`.\n"
        "- **Вызовы долгие:** одна итерация — это полная генерация языковой "
        "моделью. Поднимайте таймаут клиента (в портале "
        "`PORTAL_KGS_TIMEOUT_S`, по умолчанию 3600 с).\n\n"
        "**Ошибки.** Любой отказ возвращает JSON вида `{\"detail\": \"…\"}`. "
        "Коды: `400` — неизвестный бэкенд, `422` — нарушен контракт запроса, "
        "`502` — отказ генератора или TSM."
    ),
    openapi_tags=TAGS_METADATA,
    servers=[
        {"url": "/", "description": "Текущий хост (так открыт этот Swagger)"},
        {"url": "http://kgs:8010", "description": "Имя сервиса внутри сети docker compose"},
        {"url": "http://localhost:8010", "description": "Локальный запуск"},
    ],
)

# Сервис моделей (ленивая загрузка) и клиент TSM — единые на процесс.
_gen_service = GeneratorService(settings)
_tsm_client = build_tsm_client(settings)
app.include_router(isolated_router(_gen_service, _tsm_client))

_WEB_DIR = Path(__file__).resolve().parents[1] / "web"


@app.get("/", include_in_schema=False)
def index():
    """Минимальный web-интерфейс (бриф §8): ввод текста → реферат + траектория."""
    return FileResponse(_WEB_DIR / "index.html", media_type="text/html")


# ── Служебные эндпоинты ──────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["service"],
         summary="Живость сервиса и текущая конфигурация генерации",
         response_description="Бэкенд и модель по умолчанию, адрес TSM, "
                              "признак режима заглушки и состояние DB_DSN")
def health() -> HealthResponse:
    """Дешёвая проба: модель не грузится, TSM не опрашивается.

    `dummy: true` означает режим детерминированной заглушки — тексты не
    генерируются моделью; `db: unset` — рефераты никуда не сохраняются.
    Для проверки доступности соседей используйте `GET /deps`.
    """
    return HealthResponse(
        status="ok",
        backend=_gen_service.default_backend,
        model=_gen_service.default_model,
        dummy=settings.dummy,
        tsm_url=settings.tsm_url,
        db="configured" if settings.db_dsn else "unset",
    )


def _probe(base_url: str) -> bool:
    """Доступен ли сервис (GET {base_url}/health, короткий таймаут)."""
    try:
        return httpx.get(f"{base_url.rstrip('/')}/health",
                         timeout=settings.deps_timeout_s).status_code == 200
    except httpx.HTTPError:
        return False


@app.get("/deps", response_model=DepsResponse, tags=["service"],
         summary="Доступность соседей и перечень бэкендов генерации",
         response_description="Адреса и состояние TSM/KWE, список доступных "
                              "бэкендов и бэкенд по умолчанию")
def deps() -> DepsResponse:
    """Что можно предлагать пользователю в интерфейсе прямо сейчас.

    `tsm_ok=true` при живом TSM ИЛИ включённой заглушке TSM: без него
    итерационный режим недоступен, потому что коррекция θ ведётся по диагнозу.
    KWE опрашивается только если задан `KWE_URL` — функционально KGS в KWE не
    ходит, поле нужно интерфейсу для гейтинга полей с терминами.
    """
    tsm_ok = settings.tsm_dummy or _probe(settings.tsm_url)
    kwe_ok = _probe(settings.kwe_url) if settings.kwe_url else None
    return DepsResponse(
        tsm_url=settings.tsm_url,
        tsm_ok=tsm_ok,
        tsm_mode="dummy" if settings.tsm_dummy else "live",
        kwe_url=settings.kwe_url,
        kwe_ok=kwe_ok,
        backends=_gen_service.known_backends(),
        default_backend=_gen_service.default_backend,
        dummy=settings.dummy,
    )


@app.get("/models", response_model=ModelsResponse, tags=["models"],
         summary="Модели, доступные выбранному бэкенду",
         response_description="Модель по умолчанию для бэкенда и перечень "
                              "доступных моделей",
         responses={**ERR_BAD_REQUEST_400})
def get_models(
    backend: Optional[str] = Query(
        None,
        description="Бэкенд генерации: transformers | ollama | openrouter | "
                    "dummy. Без параметра — бэкенд по умолчанию сервиса.",
        examples=["ollama"]),
) -> ModelsResponse:
    """Что можно подставить в поле `model` запросов реферирования.

    Для `ollama` перечень берётся из самого сервиса Ollama (уже скачанные
    веса), для `openrouter` — из курируемого списка (ключ API для листинга не
    нужен, для генерации — нужен).
    """
    try:
        b = _gen_service.resolve_backend(backend)
        models = _gen_service.list(b)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return ModelsResponse(
        default=_gen_service.default_model_for(b),
        models=[ModelInfo(**m) for m in models],
    )


@app.get("/registries", response_model=RegistriesResponse, tags=["registries"],
         summary="Справочники инструкций (ι) и форматов подачи терминов (f)",
         response_description="Идентификаторы инструкций и форматов — "
                              "допустимые значения полей θ")
def get_registries() -> RegistriesResponse:
    """Допустимые значения `theta.instruction` и `theta.fmt`.

    Инструкция задаёт стиль требования к реферату (нейтральный, сжимающий,
    детализирующий, терминологический, парафразирующий…), формат — способ
    подачи ключевых терминов в промпт (список, глоссарий, дословный,
    взвешенный, инструкция, без терминов). Этими двумя осями и оперирует
    корректирующая политика цикла.
    """
    return RegistriesResponse(
        instructions=list(INSTRUCTION_IDS),
        formats=list(FORMAT_IDS),
    )


@app.post("/load_model", response_model=LoadModelResponse, tags=["models"],
          summary="Предзагрузить модель в память бэкенда",
          response_description="Модель загружена и готова к генерации; "
                               "возвращены её идентификатор и бэкенд",
          responses={**ERR_BAD_REQUEST_400,
                     502: {"model": ErrorResponse,
                           "description": "Не удалось загрузить веса: нет "
                                          "модели у провайдера, не хватило "
                                          "памяти, недоступен бэкенд"}})
def load_model(req: LoadModelRequest) -> LoadModelResponse:
    """Необязательный «прогрев»: снимает задержку первой генерации.

    Модели грузятся лениво при первом запросе реферирования, поэтому вызывать
    этот метод не обязательно. Для бэкенда `ollama` загрузка может включать
    скачивание весов — операция длится минуты (таймаут задаёт
    `KGS_OLLAMA_PULL_TIMEOUT_S`, по умолчанию 1800 с).
    """
    try:
        gen = _gen_service.load(req.model, req.backend)
    except ValueError as exc:  # неизвестный backend
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — загрузка весов может упасть по-разному
        raise HTTPException(502, f"Не удалось загрузить модель {req.model!r}: {exc}")
    return LoadModelResponse(status="ok", model=gen.id, backend=gen.backend)


# ── Реферирование ────────────────────────────────────────────────────────
def _run(generator, run: ResolvedRun) -> IterateResponse:
    """Прогон цикла с маппингом ошибок генератора/TSM в 502."""
    try:
        return run_loop(generator, _tsm_client, run, settings)
    except (GenerationError, TSMError) as exc:
        service = "TSM" if isinstance(exc, TSMError) else "Генератор"
        raise HTTPException(502, detail={
            "message": f"{service}: {exc}", "accounting": exc.accounting,
            "trajectory": exc.trajectory, "total_iterations": len(exc.trajectory),
            "stop_reason": ("protocol_violation" if isinstance(exc, ProfileConflict) else
                            "diagnosis_failed" if isinstance(exc, TSMError) else
                            "request_budget" if isinstance(exc, BudgetExceeded) else "generation_failed"),
            "policy_version": POLICY_VERSION, "selection_strategy": run.selection_strategy,
        }) from exc


def _keywords_config(run: ResolvedRun, resp: IterateResponse, generator) -> dict:
    """Конфигурация реферата r* для abstracts.keywords_config (бриф §7)."""
    best = resp.trajectory[resp.selected_iteration]
    return {
        "accounting_stage": ("before_tsm_persist" if run.diagnose and run.profile_id else "final"),
        "theta": best.theta.model_dump(),
        "keywords": run.keywords if run.use_keywords else [],
        "q": resp.selected_q,
        **resp.model_dump(include={"best_q", "best_iteration", "selected_q", "selected_iteration",
                                   "selected_class", "last_class", "ever_reached_target",
                                   "reached_target", "selection_strategy", "policy_version", "accounting"}),
        "class": best.diag_class,
        "stop_reason": resp.stop_reason,
        "profile_id": run.profile_id,
        "backend": getattr(generator, "backend", None),
        "model": getattr(generator, "id", None),
        "resolved": resp.resolved,
    }


def _persist_best(run: ResolvedRun, resp: IterateResponse, generator) -> Optional[int]:
    """Записать r* в abstracts (если задан publication_id и настроена БД).

    Метрики r* пишет TSM: повторный /diagnose с обоими id (best-effort).
    """
    writer = db.get_writer(settings.db_dsn)
    if writer is None or run.publication_id is None:
        return None
    model_name = getattr(generator, "id", None) or _gen_service.default_model
    abstract_id = writer.write_best(
        run.publication_id, model_name, resp.selected_summary,
        _keywords_config(run, resp, generator), aspect=run.aspect,
    )
    # Метрики r* пишет TSM — только для диагностируемых прогонов (lang=ru).
    # Для lang=en диагноза нет (метрика русская), TSM не зовём.
    if getattr(run, "diagnose", True) and run.profile_id:
        event = {"service": "tsm/persist", "iteration": resp.selected_iteration}
        resp.accounting["services"].append(event)
        resp.accounting["service_requests"] += 1
        started = perf_counter()
        try:  # метрики r* → TSM (пишет при обоих id); падение не критично
            _tsm_client.diagnose(
                run.original_text, resp.selected_summary, run.profile_id,
                publication_id=run.publication_id, abstract_id=abstract_id,
                target_words=resp.resolved["operator_target_words"],
                expected_encoder=run.expected_encoder,
                expected_revision=resp.trajectory[resp.selected_iteration].profile_revision,
            )
        except TSMError as exc:
            event["error"] = type(exc).__name__
        finally:
            event["seconds"] = perf_counter() - started
        writer.finalize_accounting(abstract_id, resp.accounting)
    return abstract_id


def _require_profile_for_ru(lang: str, profile_id) -> None:
    """Диагностика (lang=ru) невозможна без калибровочного профиля TSM."""
    if lang == "ru" and not profile_id:
        raise HTTPException(422, "profile_id обязателен для lang=ru (диагностика TSM)")


@app.post("/summarize", response_model=SummarizeResponse, tags=["summarize"],
          summary="Однопроходное реферирование (одна генерация)",
          response_description="Реферат и его диагноз: класс c1…c7, метрика Q "
                               "и z-отклонения (пусты при lang=en); "
                               "`abstract_id` — если реферат записан в БД",
          responses={**ERR_CONTRACT_422, **ERR_UPSTREAM_502})
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    """Одна генерация и один диагноз — без коррекции и без цикла.

    Эквивалент первой итерации `/iterate`. Подходит, когда нужен просто
    реферат с оценкой качества, а итерационная правка избыточна (или модель
    слишком дорогая, чтобы звать её несколько раз).

    **Термины.** Список `keywords` передаёт вызывающая сторона; пустой список
    означает генерацию без терминов. KGS их не извлекает.

    **Язык.** При `lang=en` реферат порождается на английском однопроходно и
    БЕЗ диагноза TSM (метрика калибрована под русский): поля класса, Q и z
    возвращаются пустыми, `profile_id` не нужен, термины не используются.

    **Запись в БД.** При переданном `publication_id` реферат сохраняется в
    `abstracts` с типом `machine`, а его метрики пишет TSM; в ответе приходит
    `abstract_id`. Без него ничего не сохраняется.
    """
    _require_profile_for_ru(req.lang, req.profile_id)
    run = ResolvedRun(
        original_text=req.original_text,
        profile_id=req.profile_id, expected_encoder=req.expected_encoder,
        expected_revision=req.expected_revision,
        operator_target_words=req.theta.target_words if req.theta else None,
        selection_strategy=req.selection_strategy, seed=req.seed, repeat=req.repeat,
        max_generation_requests=req.max_generation_requests,
        theta0=clamp_theta(req.theta) if req.theta else default_theta(settings),
        t_max=1,
        use_keywords=bool(req.keywords) and req.lang == "ru",
        use_feedback=False,
        revise=False,
        keywords=list(req.keywords),
        model_id=req.model,
        backend=req.backend,
        think=req.think,
        num_ctx=req.num_ctx,
        publication_id=req.publication_id,
        lang=req.lang,
        diagnose=(req.lang == "ru"),
        aspect=req.aspect,
        prompts=req.prompts,
    )
    generator = _gen_service.ensure(req.model, req.backend)
    resp = _run(generator, run)
    rec = resp.trajectory[0]
    abstract_id = _persist_best(run, resp, generator)
    return SummarizeResponse(
        summary=resp.selected_summary, accounting=resp.accounting, resolved=resp.resolved,
        diag_class=rec.diag_class,
        q=rec.q,
        z=rec.z, profile_id=rec.profile_id, encoder=rec.encoder,
        profile_revision=rec.profile_revision, metrics=rec.metrics,
        model=getattr(generator, "id", "unknown"),
        abstract_id=abstract_id,
    )


@app.post("/iterate", response_model=IterateResponse, tags=["iterate"],
          summary="Итерационное реферирование с коррекцией по диагнозу",
          response_description="Выбранный реферат, рекорд Q, причина останова, "
                               "полная траектория итераций (класс, Q, z, θ, "
                               "время, текст) и разрешённая конфигурация",
          responses={**ERR_CONTRACT_422, **ERR_UPSTREAM_502})
def iterate(req: IterateRequest) -> IterateResponse:
    """Основной сценарий: цикл «генерация → диагноз → коррекция θ».

    На каждой итерации TSM возвращает класс и Q, политика `π` правит параметры
    `θ`, и генерация повторяется. Останов — попадание в целевую зону `c1`,
    исчерпание `t_max` либо отсутствие улучшения. Поля best_* фиксируют рекорд Q.
    Выдачу определяет selection_strategy (R0 или R1), результат в selected_*.

    **Режимы E1–E5** — пресеты поверх трёх независимых флагов
    (`use_keywords`, `use_feedback`, `revise`). Пресет задаётся полем `mode`,
    любой флаг, переданный явно, его перекрывает; фактически применённая
    комбинация возвращается в поле `resolved`.

    **Траектория.** Поле `trajectory` содержит полную историю: по каждой
    итерации — класс, Q, z, применённое θ, время и текст реферата. Копия
    выгружается JSON-файлом, путь — в `trajectory_file`.

    **Язык.** При `lang=en` цикл сводится к одному проходу без диагноза:
    итерации без сигнала TSM смысла не имеют.

    **Длительность.** Вызов синхронный и содержит до `t_max` полных генераций
    языковой моделью — для крупных моделей это минуты. Таймаут клиента должен
    быть соответствующим.
    """
    _require_profile_for_ru(req.lang, req.profile_id)
    run = resolve_run_config(req, settings)
    generator = _gen_service.ensure(req.model, req.backend)
    resp = _run(generator, run)
    # Запись r* в БД (при publication_id) + экспорт траектории H в файл.
    resp.abstract_id = _persist_best(run, resp, generator)
    path = db.export_trajectory(resp.model_dump(by_alias=True), settings.runs_dir)
    resp.trajectory_file = str(path)
    return resp


@app.get("/model-storage", tags=["models"])
def ollama_storage():
    if _gen_service.dummy:
        raise HTTPException(503, "KGS работает в режиме имитации")
    try:
        installed = _gen_service.installed_ollama()
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "Не удалось получить список Ollama. Проверьте OLLAMA_URL и сеть KGS.") from exc
    return {"installed": installed, "suggestions": sorted(set(DEFAULT_OLLAMA_MODELS)
            | {settings.ollama_model}), "default": settings.ollama_model}


@app.post("/model-storage", tags=["models"])
def change_ollama(action: Literal["download", "delete"] = Body(),
                  name: str = Body(max_length=200, pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?(:[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?$")):
    if _gen_service.dummy:
        raise HTTPException(503, "KGS работает в режиме имитации")
    try:
        if action == "download":
            _gen_service.load(name, "ollama")
        else:
            _gen_service.delete_ollama(name)
    except KeyError as exc:
        raise HTTPException(404, "Модель уже отсутствует в Ollama") from exc
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        raise HTTPException(502, f"Ошибка Ollama — {exc}") from exc
    return {"ok": True}
