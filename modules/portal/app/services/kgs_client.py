"""HTTP-клиент к сервису KGS (FastAPI на :8010)."""
from __future__ import annotations

from typing import Any

import httpx

from app.config import settings


def _kgs_timeout() -> float | None:
    """Тайм-аут на тяжёлые KGS-запросы. 0/отрицательное → None (без лимита)."""
    t = settings.kgs_timeout
    return None if t is None or t <= 0 else float(t)


# ── Базовое: health/models/load_model/summarize (Этап 1) ─────────────
async def health() -> dict:
    if settings.kgs_dummy:
        return {"status": "dummy", "model": "dummy/echo"}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{settings.kgs_url}/health")
            r.raise_for_status()
            return r.json()
    except httpx.HTTPError as e:
        return {"status": "offline", "error": str(e)}


async def list_models() -> dict:
    if settings.kgs_dummy:
        return {"current": "dummy/echo", "available": ["dummy/echo"], "cached": ["dummy/echo"]}
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{settings.kgs_url}/models")
        r.raise_for_status()
        return r.json()


async def load_model(model_name: str) -> dict:
    if settings.kgs_dummy:
        return {"status": "ok", "model": model_name}
    async with httpx.AsyncClient(timeout=_kgs_timeout()) as client:
        r = await client.post(f"{settings.kgs_url}/load_model", json={"model_name": model_name})
        r.raise_for_status()
        return r.json()


async def summarize(
    text: str,
    keywords: list[dict[str, Any]],
    use_keywords: bool = True,
    generation_overrides: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    system_prompt_base: str | None = None,
    system_prompt_keywords_addendum: str | None = None,
) -> dict:
    if settings.kgs_dummy:
        return _dummy_summarize(text, keywords)

    payload: dict[str, Any] = {
        "text": text,
        "keywords": keywords,
        "use_keywords": use_keywords,
        "generation_overrides": generation_overrides or {},
        "model_overrides": model_overrides or {},
    }
    if system_prompt_base is not None:
        payload["system_prompt_base"] = system_prompt_base
    if system_prompt_keywords_addendum is not None:
        payload["system_prompt_keywords_addendum"] = system_prompt_keywords_addendum

    async with httpx.AsyncClient(timeout=_kgs_timeout()) as client:
        r = await client.post(f"{settings.kgs_url}/summarize", json=payload)
        r.raise_for_status()
        return r.json()


# ── Калибровка (Этап 2) ──────────────────────────────────────────────
async def list_calibrations() -> dict:
    if settings.kgs_dummy:
        return {
            "items": [
                {
                    "name": "dummy_calib.json",
                    "kind": "calibration",
                    "size_bytes": 0,
                    "modified": 0,
                    "summary": {
                        "corpus_size": 100, "calibration_method": "dummy",
                        "mu_lex": 0.4, "sigma_lex": 0.1,
                        "mu_sem": 0.7, "sigma_sem": 0.05,
                        "mu_comp": 0.2, "sigma_comp": 0.05,
                        "lex_mode": "rougeL", "rouge_measure": "p",
                        "compression_unit": "chars", "lemmatize": True,
                        "q_inf_mode": "asymmetric", "q_inf_early_stop": 0.85,
                        "classification_mode": "tau_zscore", "classification_alpha": 10.0,
                    },
                }
            ],
            "dir": "/dummy",
        }
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{settings.kgs_url}/calibrations")
        r.raise_for_status()
        return r.json()


async def get_calibration(name: str) -> dict:
    if settings.kgs_dummy:
        return {"name": name, "data": {"corpus_size": 0, "calibration_method": "dummy"}}
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{settings.kgs_url}/calibrations/{name}")
        r.raise_for_status()
        return r.json()


async def start_calibration(payload: dict[str, Any]) -> dict:
    if settings.kgs_dummy:
        return {"job_id": "dummy_job", "log_file": "/dev/null", "output": "dummy.json", "pid": 0}
    async with httpx.AsyncClient(timeout=_kgs_timeout()) as client:
        r = await client.post(f"{settings.kgs_url}/calibrations/start", json=payload)
        r.raise_for_status()
        return r.json()


async def calibration_job_status(job_id: str, tail: int = 100) -> dict:
    if settings.kgs_dummy:
        return {
            "job_id": job_id, "is_running": False, "output": "dummy.json",
            "output_ready": True, "log_tail": "(dummy)\n",
            "meta": {"job_id": job_id, "kind": "calibrate"},
        }
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(
            f"{settings.kgs_url}/calibrations/jobs/{job_id}",
            params={"tail": tail},
        )
        r.raise_for_status()
        return r.json()


# ── Итеративная генерация (Этап 2) ───────────────────────────────────
async def iterate(
    text: str,
    keywords: list[dict[str, Any]],
    calibration_name: str,
    t_max: int = 5,
    stagnation_window: int = 3,
    stagnation_eps: float = 0.01,
    theta_0: dict[str, Any] | None = None,
) -> dict:
    if settings.kgs_dummy:
        return _dummy_iterate(text, keywords, t_max)

    payload = {
        "text": text,
        "keywords": keywords,
        "calibration_name": calibration_name,
        "t_max": t_max,
        "stagnation_window": stagnation_window,
        "stagnation_eps": stagnation_eps,
        "theta_0": theta_0,
    }
    async with httpx.AsyncClient(timeout=_kgs_timeout()) as client:
        r = await client.post(f"{settings.kgs_url}/iterate", json=payload)
        r.raise_for_status()
        return r.json()


# ── Промпты диагнозов (Этап 2) ───────────────────────────────────────
async def get_prompts() -> dict:
    if settings.kgs_dummy:
        return {
            "instructions": {
                "INSTR_NEUTRAL":    "(dummy) нейтральная инструкция реферирования",
                "INSTR_TERMS":      "(dummy) использовать ключевые термины",
                "INSTR_PARAPHRASE": "(dummy) перефразировать своими словами",
                "INSTR_PRESERVE":   "(dummy) сохранять оригинальную терминологию",
                "INSTR_CONCISE":    "(dummy) сжатый реферат",
                "INSTR_EXPAND":     "(dummy) развёрнутый реферат",
            },
            "instruction_default_lengths": {
                "INSTR_NEUTRAL": 150, "INSTR_TERMS": 150, "INSTR_PARAPHRASE": 150,
                "INSTR_PRESERVE": 150, "INSTR_CONCISE": 100, "INSTR_EXPAND": 200,
            },
            "override_file": "/dummy/prompts.yaml",
            "override_active_instructions": [],
            "override_active_target_words": [],
        }
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{settings.kgs_url}/prompts")
        r.raise_for_status()
        return r.json()


async def put_prompts(
    instructions: dict[str, str] | None = None,
    target_words: dict[str, int] | None = None,
) -> dict:
    payload = {
        "instructions": instructions or {},
        "target_words": target_words or {},
    }
    if settings.kgs_dummy:
        return {"status": "ok", "applied": payload, "file": "/dummy"}
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.put(f"{settings.kgs_url}/prompts", json=payload)
        r.raise_for_status()
        return r.json()


# ── Заглушки для локальной отладки ───────────────────────────────────
def _dummy_summarize(text: str, keywords: list[dict]) -> dict:
    sents = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    head = ". ".join(sents[:2])
    kws = ", ".join(k.get("word", "") for k in keywords[:5])
    summary = f"{head}. Ключевые понятия: {kws}."
    return {
        "summary": summary,
        "keywords_used": kws,
        "prompt_tokens": 0,
        "generated_length": len(summary),
        "model": "dummy/echo",
        "time_ms": 0,
    }


def _dummy_iterate(text: str, keywords: list[dict], t_max: int) -> dict:
    """Симулирует траекторию из t_max итераций с улучшающимся q_inf."""
    sents = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    head = ". ".join(sents[:2])
    kws_top = ", ".join(k.get("word", "") for k in keywords[:5])

    classes = [(2, "Копирование"), (4, "Лекс. неполнота"), (3, "Сем. неполнота"),
               (1, "Сбалансированный"), (1, "Сбалансированный"), (1, "Сбалансированный")]
    trajectory = []
    instructions = ["INSTR_NEUTRAL", "INSTR_PARAPHRASE", "INSTR_PRESERVE", "INSTR_TERMS", "INSTR_TERMS"]
    actions = ["init", "c2(Копирование), τ↑, k↓", "c4(Лекс.неп.), k↑, words↑", "c3(Сем.неп.), k↑, FMT_GLOSSARY", ""]
    for i in range(t_max):
        cls, name = classes[min(i, len(classes) - 1)]
        q_inf = 0.45 + 0.12 * i
        trajectory.append({
            "iteration": i,
            "theta": {
                "instruction": instructions[min(i, len(instructions) - 1)],
                "format": "FMT_LIST" if i < 2 else "FMT_GLOSSARY",
                "k": 15 + i, "temperature": 0.3 + 0.05 * i, "target_words": 150,
            },
            "summary_text": f"[итер. {i}] {head}. Термины: {kws_top}.",
            "summary_chars": 100 + i * 5,
            "summary_length_words": 20 + i,
            "lex_score": 0.30 + 0.05 * i,
            "sem_score": 0.60 + 0.04 * i,
            "comp_ratio": 0.20,
            "z_lex": -1.5 + 0.5 * i, "z_sem": -1.0 + 0.3 * i, "z_comp": 0.1,
            "diagnostic_class": cls, "class_name": name, "class_code": f"c{cls}_dummy",
            "q_inf": round(q_inf, 4),
            "action_applied": actions[min(i, len(actions) - 1)],
            "prompt_tokens": 100,
            "generation_time_s": 0.1, "timing": {"total": 0.1},
        })
        if cls == 1:  # сбалансированный → останов
            break

    final = trajectory[-1]
    return {
        "best_summary": final["summary_text"],
        "best_q_inf": final["q_inf"],
        "best_iteration": len(trajectory) - 1,
        "total_iterations": len(trajectory),
        "reached_target": final["diagnostic_class"] == 1,
        "stop_reason": "reached_R_star" if final["diagnostic_class"] == 1 else "t_max_reached",
        "final_diagnostic_class": final["diagnostic_class"],
        "final_class_code": final["class_code"],
        "final_z": {"lex": final["z_lex"], "sem": final["z_sem"], "comp": final["z_comp"]},
        "best_z": {"lex": final["z_lex"], "sem": final["z_sem"], "comp": final["z_comp"]},
        "total_time_s": 0.5,
        "timing": {"total_s": 0.5, "mean_iteration_s": 0.1, "generate_s": 0.4, "bertscore_s": 0.05, "diagnose_s": 0.05},
        "trajectory": trajectory,
        "model": "dummy/echo",
        "calibration": "dummy_calib.json",
        "time_ms": 500,
    }
