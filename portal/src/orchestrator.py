"""orchestrator.py — сквозной сценарий одного документа (бриф §3).

Последовательность: (опц.) очистка текста → сохранить/найти публикацию в БД →
KWE ``/extract`` → термины в БД → KGS ``/summarize`` (однопроходно) или
``/iterate`` (итерационно; KGS внутри зовёт TSM за диагнозом и сам пишет r*
в ``abstracts``, метрики r* пишет TSM) → фиксация итога в ``portal_runs``.

Каждый шаг — с замером времени; текущий шаг пишется в ``progress`` (§4:
оператор видит, что происходит). Отмена мягкая: статус проверяется на
границах шагов; сам HTTP-вызов KGS не прерывается.

Маппинг режима на KGS: ``use_feedback=False`` → ``/summarize`` (без КС —
пустой список keywords; KGS сам разрешает use_keywords=bool(keywords)),
``use_feedback=True`` → ``/iterate`` с явными флагами. ``revise`` имеет смысл
только в итерационном режиме — в ``/summarize`` не передаётся.
"""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Optional

from .clients import Term, UpstreamError
from .db import PortalDB
from .schemas import RunConfig, RunRequest

# data/ уже в sys.path после импорта .db (поиск вверх по дереву).
from preprocessing import TextCleaner  # noqa: E402

logger = logging.getLogger("portal.orchestrator")

# source для публикаций, добавленных оператором через портал: не смешиваем
# с корпусами загрузчиков ('480', '17k', …).
PORTAL_SOURCE = "portal"


class RunCancelled(Exception):
    """Прогон отменён оператором (статус уже выставлен cancel_run'ом)."""


def execute_run(db: PortalDB, kwe, kgs, run_id: int, request: RunRequest) -> None:
    """Исполнить одиночный прогон, ведя статус/прогресс/итог в portal_runs."""
    timings: dict[str, float] = {}
    db.start_run(run_id)
    try:
        result = _run_document(db, kwe, kgs, run_id, request, timings)
    except RunCancelled:
        logger.info("Прогон %d отменён оператором", run_id)
        return
    except UpstreamError as exc:
        logger.warning("Прогон %d: сервис недоступен: %s", run_id, exc)
        db.fail_run(run_id, str(exc), result={**exc.result, "timings": timings})
        return
    except Exception as exc:                           # noqa: BLE001
        logger.exception("Прогон %d: ошибка", run_id)
        db.fail_run(run_id, f"{type(exc).__name__}: {exc}",
                    result={"timings": timings})
        return
    db.finish_run(run_id, result)
    logger.info("Прогон %d завершён: class=%s q=%.3f",
                run_id, result.get("class"), result.get("q") or 0.0)


def _run_document(db: PortalDB, kwe, kgs, run_id: int,
                  request: RunRequest, timings: dict) -> dict:
    total_started = perf_counter()
    cfg = request.config

    _step(db, run_id, "prepare")
    publication_id, text = _resolve_text(db, run_id, request, timings)

    _raise_if_cancelled(db, run_id)
    terms: list[Term] = []
    # KWE — только для русского (выделение терминов не мультиязычно). В EN-режиме
    # реферирование идёт без ключевых слов.
    if cfg.use_keywords and cfg.lang == "ru":
        _step(db, run_id, "extract")
        terms = _extract_terms(db, kwe, publication_id, text, cfg, timings)

    _raise_if_cancelled(db, run_id)

    # Множественная генерация для аспектов
    aspects = request.aspects or []
    keywords = [t.normalized for t in terms]

    if aspects:
        # Генерация аспектных рефератов
        _step(db, run_id, "generate_aspects")
        aspect_results = []

        for i, aspect in enumerate(aspects, 1):
            _raise_if_cancelled(db, run_id)
            db.update_progress(run_id, {"step": f"generate_aspect_{i}/{len(aspects)}", "aspect": aspect})

            aspect_timings = {}
            result = _generate(kgs, publication_id, text, keywords, cfg, aspect_timings, aspect=aspect)
            result["aspect"] = aspect
            aspect_results.append(result)

            # Добавляем тайминги аспекта
            timings[f"aspect_{i}_generate_s"] = aspect_timings.get("generate_s", 0)

        # Сводка по всем аспектам
        result = {
            "aspects": aspect_results,
            "aspects_count": len(aspects),
            "keywords": [{"term": t.normalized, "score": t.score} for t in terms]
        }
    else:
        # Обычная генерация без аспектов
        _step(db, run_id, "generate")
        result = _generate(kgs, publication_id, text, keywords, cfg, timings)
        result["keywords"] = [{"term": t.normalized, "score": t.score} for t in terms]

    timings["total_s"] = round(perf_counter() - total_started, 3)
    result["timings"] = timings
    return result


# ────────────────────────────────────────────────────────────────────────
# Шаги сценария
# ────────────────────────────────────────────────────────────────────────

def _resolve_text(db: PortalDB, run_id: int, request: RunRequest,
                  timings: dict) -> tuple[int, str]:
    """Публикация из БД (clean_text приоритетен) либо новая из текста."""
    if request.publication_id is not None:
        pub = db.get_publication(request.publication_id)
        if pub is None:
            raise ValueError(f"публикация {request.publication_id} не найдена")
        return pub["id"], (pub["clean_text"] or pub["full_text"])

    raw = request.text
    text = raw
    if request.config.clean:
        started = perf_counter()
        text = TextCleaner().clean(raw)
        timings["clean_s"] = round(perf_counter() - started, 3)

    title = request.title or _default_title(raw)
    publication_id = db.add_publication(
        title=title,
        full_text=raw,
        clean_text=text if request.config.clean else None,
        source=PORTAL_SOURCE,
    )
    db.set_run_publication(run_id, publication_id)
    return publication_id, text


def _default_title(text: str) -> str:
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            return line[:200]
    return "Без названия"


def _extract_terms(db: PortalDB, kwe, publication_id: int, text: str,
                   cfg: RunConfig, timings: dict) -> list[Term]:
    """KWE /extract + запись терминов в БД (конвенция KWE /batch:
    extraction_methods.name = имя метода реестра KWE)."""
    started = perf_counter()
    terms = kwe.extract(
        text,
        method=cfg.terms.method,
        top_k=cfg.terms.top_k,
        params=cfg.terms.params or None,
        doc_id=str(publication_id),
    )
    timings["extract_s"] = round(perf_counter() - started, 3)

    if terms:
        method_id = db.add_extraction_method(cfg.terms.method)
        db.add_extracted_keywords(
            publication_id, method_id,
            [(t.normalized, t.score) for t in terms])
    return terms


def _generate(kgs, publication_id: Optional[int], text: str,
              keywords: list[str], cfg: RunConfig, timings: dict, aspect: Optional[str] = None) -> dict:
    """KGS-генерация; итог приводится к единой форме для history-UI."""
    theta_payload = cfg.theta0.to_payload() if cfg.theta0 else None
    prompt_options = {"prompts": cfg.prompts.model_dump(exclude_none=True)} if cfg.prompts else {}
    prompt_options.update(selection_strategy=cfg.selection_strategy, seed=cfg.seed,
                          repeat=cfg.repeat, max_generation_requests=cfg.max_generation_requests)
    if cfg.expected_revision:
        prompt_options["expected_revision"] = cfg.expected_revision
    if cfg.expected_encoder:
        prompt_options["expected_encoder"] = cfg.expected_encoder
    started = perf_counter()

    # EN-режим — однопроходно, без диагноза (итерации требуют TSM). Итерационный
    # путь только для русского.
    if cfg.use_feedback and cfg.lang == "ru":
        data = kgs.iterate(
            original_text=text,
            keywords=keywords,
            profile_id=cfg.profile_id,
            use_keywords=cfg.use_keywords,
            use_feedback=True,
            revise=cfg.revise,
            theta0=theta_payload,
            t_max=cfg.t_max,
            model=cfg.model,
            backend=cfg.backend,
            think=cfg.think,
            num_ctx=cfg.num_ctx,
            lang=cfg.lang,
            publication_id=publication_id,
            aspect=aspect,
            **prompt_options,
        )
        timings["generate_s"] = round(perf_counter() - started, 3)
        if cfg.selection_strategy == "R1" and data.get("selection_strategy") != "R1":
            raise UpstreamError("KGS", "Сервис не подтвердил R1")
        best = _selected_record(data)
        return {
            **{key: data.get(key) for key in ("best_q", "selected_iteration", "selected_q",
                "selected_class", "last_class", "ever_reached_target", "selection_strategy",
                "policy_version", "accounting")},
            "summary": data.get("selected_summary", data.get("best_summary")),
            "class": best.get("class"),
            "q": data.get("selected_q", data.get("best_q")),
            "z": best.get("z"),
            **{key: best.get(key) for key in ("profile_id", "encoder", "profile_revision", "metrics")},
            "model": data.get("model"),
            "abstract_id": data.get("abstract_id"),
            "iterations": data.get("total_iterations"),
            "best_iteration": data.get("best_iteration"),  # для пометки r* в UI
            "stop_reason": data.get("stop_reason"),
            "reached_target": data.get("reached_target"),
            "trajectory": data.get("trajectory"),
            "trajectory_file": data.get("trajectory_file"),
            "resolved": data.get("resolved"),
        }

    data = kgs.summarize(
        original_text=text,
        keywords=keywords,        # без КС — пустой список (KGS сам разрешит)
        profile_id=cfg.profile_id,
        theta=theta_payload,
        model=cfg.model,
        backend=cfg.backend,
        think=cfg.think,
        num_ctx=cfg.num_ctx,
        lang=cfg.lang,
        publication_id=publication_id,
        aspect=aspect,
        **prompt_options,
    )
    timings["generate_s"] = round(perf_counter() - started, 3)
    return {
        "summary": data.get("summary"),
        "class": data.get("class"),
        "q": data.get("q"),
        "z": data.get("z"),
        **{key: data.get(key) for key in ("profile_id", "encoder", "profile_revision", "metrics")},
        "model": data.get("model"),
        "abstract_id": data.get("abstract_id"),
        "iterations": 1,
        "stop_reason": None,
        "reached_target": None,
        "trajectory": None,
        "trajectory_file": None,
        "resolved": data.get("resolved"),
        "accounting": data.get("accounting"),
        "policy_version": (data.get("resolved") or {}).get("policy_version"),
        "selection_strategy": (data.get("resolved") or {}).get("selection_strategy"),
        "best_q": data.get("q"), "best_iteration": 0,
        "selected_q": data.get("q"), "selected_iteration": 0,
        "selected_class": data.get("class"), "last_class": data.get("class"),
        "ever_reached_target": data["class"] == "c1" if data.get("class") else None,
    }


def _selected_record(data: dict) -> dict:
    """Запись траектории лучшей итерации (class/z берутся из неё)."""
    trajectory = data.get("trajectory") or []
    best_iteration = data.get("selected_iteration", data.get("best_iteration"))
    for record in trajectory:
        if record.get("iteration") == best_iteration:
            return record
    if trajectory:
        raise UpstreamError("KGS", "Индекс выдачи отсутствует в траектории")
    return {}


# ────────────────────────────────────────────────────────────────────────
# Служебное
# ────────────────────────────────────────────────────────────────────────

def _step(db: PortalDB, run_id: int, step: str) -> None:
    db.update_progress(run_id, {"step": step})


def _raise_if_cancelled(db: PortalDB, run_id: int) -> None:
    if db.get_run_status(run_id) == "cancelled":
        raise RunCancelled
