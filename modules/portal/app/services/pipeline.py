"""Оркестратор сквозного сценария Этапа 1.

Шаги: clean (опц.) -> KWE -> KGS -> TSM-метрики -> запись в БД.

Прогресс хранится в памяти процесса (TASKS dict). Подходит для пилота
с одним пользователем; в Этапе 3 может быть заменено на хранение в БД
или Redis.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from app.services import db, kgs_client, kwe_client, tsm_metrics

logger = logging.getLogger(__name__)


@dataclass
class TaskParams:
    title: str
    text: str
    clean_text: bool = False
    # KWE
    kwe_method_label: str = "KWE-default"
    kwe_top_k: int = 30
    kwe_overrides: dict[str, Any] = field(default_factory=dict)
    # KGS
    kgs_model: str | None = None  # None = текущая в KGS-сервисе
    kgs_use_keywords: bool = True
    kgs_generation_overrides: dict[str, Any] = field(default_factory=dict)
    kgs_model_overrides: dict[str, Any] = field(default_factory=dict)
    kgs_system_prompt_base: str | None = None
    kgs_system_prompt_keywords_addendum: str | None = None
    # Режим генерации:
    #   "single"     — однократный вызов /summarize (E2/E3)
    #   "iterative"  — Алгоритм 2.1 через /iterate (E4)
    kgs_mode: str = "single"
    iter_calibration: str | None = None
    iter_t_max: int = 5
    iter_stagnation_window: int = 3
    iter_stagnation_eps: float = 0.01
    iter_theta_0: dict[str, Any] | None = None
    # TSM
    compute_metrics: bool = True
    use_bertscore: bool = False
    bertscore_device: str = "cpu"


@dataclass
class TaskState:
    id: str
    status: str = "pending"  # pending | running | done | error
    step: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    pub_id: int | None = None
    abstract_id: int | None = None
    keywords: list[dict] = field(default_factory=list)
    summary: str = ""
    summary_meta: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    iterative: dict[str, Any] = field(default_factory=dict)  # full /iterate response when mode=iterative
    timings: dict[str, float] = field(default_factory=dict)  # per-step seconds
    error: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# In-memory store
TASKS: dict[str, TaskState] = {}


def create_task(params: TaskParams) -> TaskState:
    task = TaskState(id=str(uuid.uuid4())[:8], params=asdict(params))
    TASKS[task.id] = task
    return task


def get_task(task_id: str) -> TaskState | None:
    return TASKS.get(task_id)


def list_tasks() -> list[TaskState]:
    return sorted(TASKS.values(), key=lambda t: -t.started_at)


# Невидимые символы: zero-width space (U+200B), ZWNJ (U+200C),
# ZWJ (U+200D), LRM/RLM (U+200E/F), BOM (U+FEFF), soft hyphen (U+00AD)
_INVISIBLE_RE = re.compile(
    "[​‌‍‎‏﻿­]"
)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _basic_clean(text: str) -> str:
    """Минимальная очистка: убрать невидимые символы и схлопнуть whitespace."""
    cleaned = _INVISIBLE_RE.sub("", text)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


async def run_task(task_id: str, params: TaskParams) -> None:
    """Фоновое исполнение пайплайна. Обновляет TASKS[task_id] по ходу."""
    task = TASKS[task_id]
    task.status = "running"

    try:
        # ── 1. Clean text (опционально) ──────────────────────────────
        t_clean = time.time()
        text = params.text.strip()
        if params.clean_text:
            task.step = "clean"
            text = _basic_clean(text)
        task.timings["clean"] = round(time.time() - t_clean, 3)

        # ── 2. Сохраняем публикацию ──────────────────────────────────
        task.step = "save_publication"
        if db.is_available():
            task.pub_id = db.add_publication(
                title=params.title or "(без названия)",
                full_text=params.text,
                clean_text=text if params.clean_text else None,
                tag="portal",
            )
        else:
            logger.warning("DB недоступен, публикация не сохранена")

        # ── 3. KWE ───────────────────────────────────────────────────
        task.step = "kwe"
        t_kwe = time.time()
        kwe_resp = await kwe_client.extract(
            text, params.kwe_top_k, params.kwe_overrides,
        )
        task.timings["kwe"] = round(time.time() - t_kwe, 3)
        kw_items = kwe_resp.get("keywords", [])
        task.keywords = kw_items

        kw_for_kgs = [
            {"word": k.get("normalized_surface_form", ""), "weight": k.get("score", 0.0)}
            for k in kw_items
            if k.get("normalized_surface_form")
        ]

        if task.pub_id is not None and kw_for_kgs:
            try:
                db.add_extracted_keywords(
                    task.pub_id, params.kwe_method_label,
                    [(k["word"], k["weight"]) for k in kw_for_kgs],
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Не удалось сохранить ключевые слова: %s", e)

        # ── 4. KGS ───────────────────────────────────────────────────
        t_kgs = time.time()
        if params.kgs_mode == "iterative":
            if not params.iter_calibration:
                raise RuntimeError("Для итеративного режима нужно указать calibration_name")
            task.step = "kgs.iterate"
            iter_resp = await kgs_client.iterate(
                text=text,
                keywords=kw_for_kgs,
                calibration_name=params.iter_calibration,
                t_max=params.iter_t_max,
                stagnation_window=params.iter_stagnation_window,
                stagnation_eps=params.iter_stagnation_eps,
                theta_0=params.iter_theta_0,
            )
            task.iterative = iter_resp
            task.summary = iter_resp.get("best_summary", "")
            task.summary_meta = {
                "model": iter_resp.get("model", "unknown"),
                "prompt_tokens": None,
                "generated_length": len(task.summary),
                "time_ms": iter_resp.get("time_ms"),
                "keywords_used": ", ".join(k["word"] for k in kw_for_kgs[:10]),
                "iterations": iter_resp.get("total_iterations"),
                "reached_target": iter_resp.get("reached_target"),
                "stop_reason": iter_resp.get("stop_reason"),
                "best_iteration": iter_resp.get("best_iteration"),
                "best_q_inf": iter_resp.get("best_q_inf"),
                "calibration": iter_resp.get("calibration"),
            }
        else:
            task.step = "kgs.summarize"
            kgs_resp = await kgs_client.summarize(
                text=text,
                keywords=kw_for_kgs,
                use_keywords=params.kgs_use_keywords,
                generation_overrides=params.kgs_generation_overrides,
                model_overrides=params.kgs_model_overrides,
                system_prompt_base=params.kgs_system_prompt_base,
                system_prompt_keywords_addendum=params.kgs_system_prompt_keywords_addendum,
            )
            task.summary = kgs_resp.get("summary", "")
            task.summary_meta = {
                "model": kgs_resp.get("model", params.kgs_model or "unknown"),
                "prompt_tokens": kgs_resp.get("prompt_tokens"),
                "generated_length": kgs_resp.get("generated_length"),
                "time_ms": kgs_resp.get("time_ms"),
                "keywords_used": kgs_resp.get("keywords_used", ""),
            }
        task.timings["kgs"] = round(time.time() - t_kgs, 3)

        if task.pub_id is not None and task.summary:
            try:
                model_full = task.summary_meta.get("model") or "unknown"
                if "/" in model_full:
                    model_name, model_version = model_full.split("/", 1)
                else:
                    model_name, model_version = model_full, None
                task.abstract_id = db.add_machine_abstract(
                    pub_id=task.pub_id,
                    text=task.summary,
                    model_name=model_name,
                    model_version=model_version,
                    keywords_config={
                        "use_keywords": params.kgs_use_keywords,
                        "method": params.kwe_method_label,
                        "top_k": params.kwe_top_k,
                    },
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Не удалось сохранить реферат: %s", e)

        # ── 5. TSM-метрики ───────────────────────────────────────────
        if params.compute_metrics and task.summary:
            task.step = "metrics"
            t_tsm = time.time()
            # явный subset вместо None: чётко выражаем намерение и не
            # тащим случайно тяжёлые BLEURT/BERTScore без галочки
            metrics_subset = set(tsm_metrics.LIGHT_METRICS)
            if params.use_bertscore:
                metrics_subset.add("bertscore")
            task.metrics = tsm_metrics.compute(
                source=text,
                summary=task.summary,
                reference=None,
                device=params.bertscore_device,
                metrics_subset=metrics_subset,
            )

            # Запись метрик в БД (text_vs_machine)
            if task.pub_id and task.abstract_id and task.metrics.get("available"):
                _persist_metrics(task)
            task.timings["tsm"] = round(time.time() - t_tsm, 3)

        task.status = "done"
        task.step = "done"

    except Exception as e:  # noqa: BLE001
        logger.exception("Pipeline failed for task %s", task_id)
        task.status = "error"
        task.error = str(e)
    finally:
        task.finished_at = time.time()


def _persist_metrics(task: TaskState) -> None:
    ot_sr = task.metrics.get("ot_sr") or {}
    flat = _flatten_metric_block(ot_sr)
    flat["compression_ratio"] = task.metrics.get("compression_ratio")
    for name, value in flat.items():
        if value is None:
            continue
        try:
            db.add_metric(
                pub_id=task.pub_id,
                abstract_id=task.abstract_id,
                comparison_type="text_vs_machine",
                metric_name=name,
                metric_value=float(value),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Не удалось записать метрику %s: %s", name, e)


def _flatten_metric_block(block: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    rouge = block.get("rouge") or {}
    if isinstance(rouge, dict):
        for rk in ("rouge1", "rouge2", "rougeL"):
            sub = rouge.get(rk) or {}
            if isinstance(sub, dict):
                for k in ("p", "r", "f"):
                    if sub.get(k) is not None:
                        flat[f"{rk}_{k}"] = sub[k]
    for simple in ("bleu", "chrf", "meteor", "bleurt"):
        v = block.get(simple)
        if isinstance(v, (int, float)):
            flat[simple] = v
    bs = block.get("bertscore")
    if isinstance(bs, dict):
        for k in ("precision", "recall", "f1"):
            if bs.get(k) is not None:
                flat[f"bertscore_{k}"] = bs[k]
    return flat
