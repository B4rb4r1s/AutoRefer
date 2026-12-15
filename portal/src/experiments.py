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
                   pub_ids: list[int], out_dir: Path,
                   skip_existing: bool = False) -> None:
    """Прогнать эксперимент над выборкой, ведя прогресс/итог в БД + CSV.

    ``out_dir`` — куда класть CSV; выбирает вызывающий: исследование передаёт
    свой ``study_<id>/experiments/``, одиночный запуск — ``results/experiments/``.

    ``skip_existing`` (для возобновления, §9): документы, у которых уже есть
    успешный элемент под этим экспериментом, пропускаются — прерванный
    эксперимент можно перезапустить с той же строкой и он продолжит с места
    остановки. Итог считается по ВСЕМ элементам эксперимента (aggregate_items),
    поэтому пропуски учтены корректно.
    """
    db.start_run(experiment_id)
    total = len(pub_ids)
    processed = 0
    error: str | None = None

    try:
        done_pubs = _done_publications(db, experiment_id) if skip_existing else set()
        failed = 0
        for index, pub_id in enumerate(pub_ids):
            if db.get_run_status(experiment_id) == "cancelled":
                logger.info("Эксперимент %d отменён на документе %d/%d",
                            experiment_id, index, total)
                break
            if pub_id in done_pubs:
                processed += 1
                _progress(db, experiment_id, total, processed, failed, pub_id, index + 1)
                continue

            item_id = db.create_run(
                "experiment_item", config_dict,
                publication_id=pub_id, parent_id=experiment_id)
            request = RunRequest(publication_id=pub_id, config=RunConfig(**config_dict))
            execute_run(db, kwe, kgs, item_id, request)

            processed += 1
            if db.get_run(item_id)["status"] == "error":
                failed += 1
            _progress(db, experiment_id, total, processed, failed, pub_id, index + 1)
    except Exception as exc:                           # noqa: BLE001
        # Сбой УРОВНЯ ЦИКЛА (ошибки отдельных документов ловит execute_run):
        # обрыв БД, невалидная конфигурация. Не теряем ни причину, ни то, что
        # успело посчитаться — итог и CSV пишутся в finally.
        logger.exception("Эксперимент %d: сбой цикла", experiment_id)
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _finalize_experiment(db, experiment_id, total, processed, out_dir, error)


def _finalize_experiment(db, experiment_id: int, total: int, processed: int,
                         out_dir: Path, error: str | None) -> None:
    """Зафиксировать итог и записать CSV — при любом исходе (успех/сбой/отмена).

    Каждый шаг обособлен: недоступность БД не должна помешать записать файл, а
    непишущийся файл — зафиксировать статус.
    """
    summary: dict = {"total": total, "processed": processed}
    try:
        summary.update(aggregate_items(db, experiment_id))
    except Exception as exc:                           # noqa: BLE001
        logger.warning("Эксперимент %d: агрегаты не собраны: %s", experiment_id, exc)
    try:
        summary["csv"] = str(write_experiment_csv(db, experiment_id, out_dir))
    except Exception as exc:                           # noqa: BLE001
        logger.warning("Эксперимент %d: CSV не записан: %s", experiment_id, exc)

    try:
        if error is not None:
            db.fail_run(experiment_id, error, result=summary)
        elif db.get_run_status(experiment_id) == "cancelled":
            # Отменённый сохраняет частичный итог, но остаётся cancelled.
            summary["cancelled"] = True
            db.set_result(experiment_id, summary)
        else:
            db.finish_run(experiment_id, summary)
    except Exception as exc:                           # noqa: BLE001
        logger.error("Эксперимент %d: статус не записан: %s", experiment_id, exc)
        return
    logger.info("Эксперимент %d завершён: обработано %d/%d, ошибок %s%s",
                experiment_id, processed, total, summary.get("failed"),
                f", СБОЙ: {error}" if error else "")


def _done_publications(db, experiment_id: int) -> set:
    """id публикаций с успешным элементом под экспериментом (для skip_existing)."""
    _, items = db.list_runs(
        kind="experiment_item", parent_id=experiment_id, limit=1_000_000)
    return {it["publication_id"] for it in items if it["status"] == "done"}


def aggregate_items(db, parent_id: int) -> dict:
    """Агрегаты по элементам под родителем (эксперимент или конфигурация study).

    Считается по всем done-элементам, поэтому корректно и при пропусках
    (возобновление): mean_q, доля c1, средние z по осям, среднее итераций,
    доля досрочной остановки (§9).
    """
    _, items = db.list_runs(
        kind="experiment_item", parent_id=parent_id, limit=1_000_000)
    q_values: list[float] = []
    iters: list[int] = []
    z_values = {"lex": [], "sem": [], "comp": []}
    class_counts: dict[str, int] = {}
    early = []
    failed = succeeded = 0

    for it in items:
        if it["status"] == "error":
            failed += 1
            continue
        if it["status"] != "done":
            continue
        succeeded += 1
        r = it.get("result") or {}
        if r.get("q") is not None:
            q_values.append(r["q"])
        cls = r.get("class")
        if cls:
            class_counts[cls] = class_counts.get(cls, 0) + 1
        if r.get("iterations") is not None:
            iters.append(r["iterations"])
        z = r.get("z") or {}
        for axis in z_values:
            if z.get(axis) is not None:
                z_values[axis].append(z[axis])
        if r.get("reached_target") is not None:
            early.append(r["reached_target"])

    return {
        "count": succeeded,
        "failed": failed,
        "mean_q": _mean(q_values),
        "share_c1": (round(class_counts.get("c1", 0) / sum(class_counts.values()), 4)
                     if class_counts else None),
        "mean_iterations": _mean(iters),
        "mean_z": {axis: _mean(vals) for axis, vals in z_values.items()},
        "share_early_stop": _mean(early),
        "by_class": class_counts,
    }


def _mean(xs) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _progress(db, experiment_id, total, processed, failed,
              current_publication=None, current_index=0) -> None:
    db.update_progress(experiment_id, {
        "total": total, "processed": processed, "failed": failed,
        "current_index": current_index,
        "current_publication": current_publication,
    })
