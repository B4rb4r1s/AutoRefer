"""experiments.py — пакетный запуск конфигурации над выборкой (бриф §5).

Эксперимент = одна ``RunConfig`` (§4), применённая к подвыборке корпуса (§8).
Каждый документ обрабатывается тем же оркестратором, что и одиночный прогон
(переиспользование §3), как отдельный прогон ``experiment_item`` с ссылкой на
родительский ``experiment``. Прогресс (всего/обработано/ошибок/текущий) и
агрегаты ведутся в БД; на финале — CSV-выгрузка в ``results/``.

Отмена мягкая: статус эксперимента проверяется на границе документа (текущий
документ дорабатывается, оставшиеся не запускаются). Провенанс §9: строка
эксперимента хранит и конфигурацию, и выборку (``{"config", "selection"}``).

Полноценный факторный перебор многих конфигураций — отдельная фаза §9; здесь
достаточно одной конфигурации над выборкой (бриф §5).
"""

from __future__ import annotations

import logging
from pathlib import Path

from .orchestrator import execute_run
from .results import write_experiment_csv
from .schemas import CorpusSelection, RunConfig, RunRequest

logger = logging.getLogger("portal.experiments")


def wrap_experiment_config(config: RunConfig, selection: CorpusSelection) -> dict:
    """Конфигурация строки эксперимента: сама RunConfig + выборка (провенанс)."""
    return {"config": config.model_dump(mode="json"),
            "selection": selection.model_dump(mode="json")}


def inner_config(stored: dict) -> dict:
    """Достать RunConfig-словарь из строки эксперимента (терпим к обеим формам)."""
    if isinstance(stored, dict) and "config" in stored and "profile_id" not in stored:
        return stored["config"]
    return stored          # на случай плоской формы


def resolve_selection(db, selection: CorpusSelection) -> list[int]:
    """Подвыборка §8: явные id (с сохранением порядка) либо фильтры корпуса."""
    if selection.ids:
        return list(dict.fromkeys(selection.ids))
    pubs = db.list_publications(
        source=selection.source or None, tag=selection.tag, limit=selection.limit)
    return [p["id"] for p in pubs]


def run_experiment(db, kwe, kgs, experiment_id: int, config_dict: dict,
                   pub_ids: list[int], results_dir: Path) -> None:
    """Прогнать эксперимент над выборкой, ведя прогресс/итог в БД + CSV."""
    db.start_run(experiment_id)
    total = len(pub_ids)
    processed = failed = 0
    q_values: list[float] = []
    class_counts: dict[str, int] = {}
    _progress(db, experiment_id, total, processed, failed)

    for index, pub_id in enumerate(pub_ids):
        if db.get_run_status(experiment_id) == "cancelled":
            logger.info("Эксперимент %d отменён на документе %d/%d",
                        experiment_id, index, total)
            break

        item_id = db.create_run(
            "experiment_item", config_dict,
            publication_id=pub_id, parent_id=experiment_id)
        request = RunRequest(publication_id=pub_id, config=RunConfig(**config_dict))
        execute_run(db, kwe, kgs, item_id, request)

        item = db.get_run(item_id)
        processed += 1
        if item["status"] == "error":
            failed += 1
        else:
            r = item.get("result") or {}
            if r.get("q") is not None:
                q_values.append(r["q"])
            cls = r.get("class")
            if cls:
                class_counts[cls] = class_counts.get(cls, 0) + 1
        _progress(db, experiment_id, total, processed, failed, pub_id, index + 1)

    summary = _summary(total, processed, failed, q_values, class_counts)
    try:
        summary["csv"] = str(write_experiment_csv(db, experiment_id, results_dir))
    except Exception as exc:                           # noqa: BLE001
        logger.warning("Эксперимент %d: CSV не записан: %s", experiment_id, exc)

    # Отменённый эксперимент сохраняет частичный итог, но остаётся cancelled.
    if db.get_run_status(experiment_id) == "cancelled":
        summary["cancelled"] = True
        db.set_result(experiment_id, summary)
    else:
        db.finish_run(experiment_id, summary)
    logger.info("Эксперимент %d завершён: обработано %d/%d, ошибок %d",
                experiment_id, processed, total, failed)


def _progress(db, experiment_id, total, processed, failed,
              current_publication=None, current_index=0) -> None:
    db.update_progress(experiment_id, {
        "total": total, "processed": processed, "failed": failed,
        "current_index": current_index,
        "current_publication": current_publication,
    })


def _summary(total, processed, failed, q_values, class_counts) -> dict:
    succeeded = processed - failed
    return {
        "total": total, "processed": processed, "failed": failed,
        "mean_q": round(sum(q_values) / len(q_values), 4) if q_values else None,
        "share_c1": (round(class_counts.get("c1", 0) / succeeded, 4)
                     if succeeded else None),
        "by_class": class_counts,
    }
