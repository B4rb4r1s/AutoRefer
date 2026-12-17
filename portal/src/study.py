"""study.py — задел движка экспериментов Главы 4 (бриф §9): факторный перебор.

Исследование (study) — верхний уровень над базовым запуском (§5): факторный
дизайн (декартово произведение осей) даёт список конфигураций, каждая
исполняется как эксперимент (`experiments.run_experiment`) над одной и той же
выборкой. Базовый запуск НЕ переписывается — движок надстраивается над ним.

Свойства раннера (§9):
- **идемпотентность/возобновляемость:** конфигурация сопоставляется с уже
  существующим экспериментом под исследованием по сигнатуре; завершённые
  пропускаются, недоделанные продолжаются (``run_experiment(skip_existing=True)``);
- **провенанс:** каждый элемент хранит полную ``RunConfig`` (модель, бэкенд,
  θ0, профиль, источник терминов); исследование хранит дизайн, выборку и снимок
  версий сервисов.

Сводки (§9) — агрегаты модель × режим — в `study_summary`; экспорт таблиц
(CSV/Markdown/LaTeX) — в `results.write_study_tables`. Построение рисунков
Главы 4 — не здесь: визуализацией диагностических распределений владеет дашборд
TSM; portal отдаёт машиночитаемые таблицы (CSV) и `summary.json`, из которых
рисунки регенерируются в дашборде/ноутбуке одной командой.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
from pathlib import Path
from typing import Optional

from .experiments import aggregate_items, run_experiment
from .results import study_experiments_dir
from .schemas import RunConfig

logger = logging.getLogger("portal.study")

# Оси перебора (бриф §9). Ключ — имя оси, значение — куда уровень ложится в
# RunConfig. Уровни задаёт оператор; ось без уровней в переборе не участвует.
FLAG_AXES = ("use_keywords", "use_feedback", "revise")
# think — размышление reasoning-модели (уровни false/true/None); num_ctx —
# контекстное окно Ollama (уровни 4096/…/None=максимум модели). Обе — оси
# генерации, отдельные от режима и не часть канонического θ; влияют на Q.
FIELD_AXES = ("repeat", "selection_strategy", "model", "backend", "t_max", "profile_id", "think", "num_ctx")
THETA_AXES = ("instruction", "fmt", "k", "temperature", "target_words")
# Ось ПАР «бэкенд · модель» (уровень — строка "backend|model"). Нужна потому,
# что независимые оси model × backend дают невалидные комбинации (локальный
# ollama с облачным id модели): модель принадлежит своему бэкенду. Уровень
# задаёт ОБА поля сразу — так сравниваются локальные и облачные технологии
# (в т.ч. одна модель через разные бэкенды).
MODEL_BACKEND_AXIS = "model_backend"
GRID_AXES = (FLAG_AXES + FIELD_AXES + ("terms_method", MODEL_BACKEND_AXIS)
             + THETA_AXES)
_MB_SEP = "|"

# Пресеты режима для читаемой метки группы (совпадает с UI/KGS).
_MODE_PRESETS = {
    (False, False, False): "E1", (True, False, False): "E2",
    (False, True, False): "E3", (True, True, False): "E4",
    (True, True, True): "E5",
}


def split_model_backend(level: str) -> tuple[Optional[str], str]:
    """Уровень оси пар: "backend|model" → (backend, model).

    Без разделителя уровень считается моделью бэкенда по умолчанию
    (backend=None → KGS применит свой дефолтный).
    """
    if _MB_SEP in level:
        backend, model = level.split(_MB_SEP, 1)
        return (backend.strip() or None), model.strip()
    return None, level.strip()


def _apply_axis(cfg: dict, axis: str, value) -> None:
    if axis == MODEL_BACKEND_AXIS:
        backend, model = split_model_backend(str(value))
        cfg["backend"] = backend
        cfg["model"] = model
    elif axis in FLAG_AXES or axis in FIELD_AXES:
        cfg[axis] = value
    elif axis == "terms_method":
        cfg.setdefault("terms", {})
        cfg["terms"]["method"] = value
    elif axis in THETA_AXES:
        cfg.setdefault("theta0", {})
        if cfg["theta0"] is None:
            cfg["theta0"] = {}
        cfg["theta0"][axis] = value
    else:
        raise ValueError(f"неизвестная ось перебора: {axis}")


def _canonicalize(cfg: dict, base_dict: dict) -> dict:
    """Обнулить оси, нерелевантные в данном режиме, до значений базы.

    Иначе перебор плодит дубликаты-прогоны: комбинации, различающиеся только
    неиспользуемой осью, эквивалентны. Правила совпадают с зависимостями UI
    (`syncModeDeps`):
    - **без КС** (``use_keywords=False``) источник терминов и КС-поля θ0
      (``k``, ``fmt``) не влияют на прогон;
    - **без итераций** (``use_feedback=False``) ревизии не бывает
      (``revise=False``) и бюджет ``t_max`` не важен.
    """
    cfg = json.loads(json.dumps(cfg))
    if not cfg.get("use_keywords"):
        cfg["terms"] = json.loads(json.dumps(base_dict.get("terms")))
        if cfg.get("theta0") is not None:
            base_theta = base_dict.get("theta0") or {}
            cfg["theta0"]["k"] = base_theta.get("k")
            cfg["theta0"]["fmt"] = base_theta.get("fmt")
    if not cfg.get("use_feedback"):
        cfg["revise"] = False
        cfg["t_max"] = base_dict.get("t_max")
    return cfg


def build_grid(base: RunConfig, factors: dict) -> list[dict]:
    """Декартово произведение осей → список УНИКАЛЬНЫХ конфигураций.

    ``factors`` — {ось: [уровни]}; оси без уровней игнорируются. Каждая
    комбинация накладывается на ``base``, канонизируется (нерелевантные в
    режиме оси сбрасываются, см. ``_canonicalize``) и дедуплицируется по
    сигнатуре — так «без КС × N методов» даёт одну конфигурацию, а комбинации
    ревизии без итераций исключаются. Порядок — первого появления.
    """
    active = [(a, list(levels)) for a, levels in factors.items() if levels]
    for axis, _ in active:
        if axis not in GRID_AXES:
            raise ValueError(
                f"ось {axis!r} не поддерживается; доступны: {GRID_AXES}")

    base_dict = base.model_dump(mode="json")
    if not active:
        return [_canonicalize(RunConfig(**base_dict).model_dump(mode="json"), base_dict)]

    names = [a for a, _ in active]
    configs: list[dict] = []
    seen: set[str] = set()
    for combo in itertools.product(*[levels for _, levels in active]):
        cfg = json.loads(json.dumps(base_dict))       # глубокая копия
        for axis, value in zip(names, combo):
            _apply_axis(cfg, axis, value)
        cfg = _canonicalize(RunConfig(**cfg).model_dump(mode="json"), base_dict)
        sig = config_signature(cfg)
        if sig in seen:
            continue
        seen.add(sig)
        configs.append(cfg)
    return configs


def grid_size(base: RunConfig, factors: dict) -> int:
    """Реальный размер сетки (после канонизации/дедупликации осей)."""
    return len(build_grid(base, factors))


def config_signature(cfg: dict) -> str:
    """Стабильная короткая сигнатура конфигурации (для идемпотентности)."""
    # Preserve pre-pin signatures when resuming legacy studies.
    if cfg.get("expected_revision") is None:
        cfg = {k: v for k, v in cfg.items() if k != "expected_revision"}
    canon = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:16]


def mode_label(cfg: dict) -> str:
    """Читаемая метка режима: пресет E1–E5 либо флаги kw/fb/rev."""
    flags = (bool(cfg.get("use_keywords")), bool(cfg.get("use_feedback")),
             bool(cfg.get("revise")))
    return _MODE_PRESETS.get(flags,
                             f"kw{int(flags[0])}/fb{int(flags[1])}/rev{int(flags[2])}")


def run_study(db, kwe, kgs, study_id: int, base_dict: dict, factors: dict,
              pub_ids: list[int], results_dir: Path) -> None:
    """Прогнать факторный перебор: конфигурация → эксперимент над выборкой.

    Идемпотентно/возобновляемо: конфигурации с уже завершённым экспериментом
    под исследованием пропускаются; недоделанные — продолжаются.
    """
    db.start_run(study_id)
    error: str | None = None
    failed_configs = 0

    try:
        base_dict = dict(base_dict)
        revisions = base_dict.pop("_profile_revisions", {})
        plan = (db.get_run(study_id) or {}).get("config") or {}
        configs = plan.get("planned_configs") or build_grid(RunConfig(**base_dict), factors)
        for cfg in configs:
            if cfg.get("profile_id") in revisions:
                cfg["expected_revision"] = revisions[cfg["profile_id"]]
        total = len(configs)

        # Существующие эксперименты под исследованием — для возобновления.
        _, existing = db.list_runs(kind="experiment", parent_id=study_id,
                                   limit=1_000_000)
        by_sig = {config_signature(e["config"]): e for e in existing}

        done = 0
        for index, cfg in enumerate(configs):
            if db.get_run_status(study_id) == "cancelled":
                logger.info("Исследование %d отменено на конфигурации %d/%d",
                            study_id, index, total)
                break
            try:
                exp = by_sig.get(config_signature(cfg))
                if exp and exp["status"] == "done":
                    continue                    # уже посчитана (идемпотентность)
                exp_id = exp["id"] if exp else db.create_run(
                    "experiment", cfg, parent_id=study_id)
                # CSV конфигурации — внутрь каталога исследования, а не вперемешку.
                run_experiment(db, kwe, kgs, exp_id, cfg, pub_ids,
                               study_experiments_dir(results_dir, study_id),
                               skip_existing=True)
            except Exception:                          # noqa: BLE001
                # Одна конфигурация не должна ронять весь перебор: помечаем её
                # и идём дальше (возобновление позже доделает недостающее).
                logger.exception("Исследование %d: конфигурация %d/%d упала",
                                 study_id, index + 1, total)
                failed_configs += 1
            finally:
                done += 1
                _study_progress(db, study_id, total, done, index + 1)
    except Exception as exc:                           # noqa: BLE001
        logger.exception("Исследование %d: сбой перебора", study_id)
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _finalize_study(db, study_id, results_dir, error, failed_configs)


def _finalize_study(db, study_id: int, results_dir: Path, error: str | None,
                    failed_configs: int = 0) -> None:
    """Зафиксировать статус и записать таблицы — при любом исходе.

    Порядок важен: СНАЧАЛА статус, потом файлы. Во-первых, статус — главное,
    что нельзя потерять (его не восстановишь, в отличие от таблиц: они
    регенерируются из БД). Во-вторых, провенанс читает статус из БД — записав
    файлы раньше, мы бы навсегда сохранили в них «running» у завершённого
    исследования. Пути к файлам дописываются в result отдельно.
    """
    summary: dict = {}
    try:
        summary = study_summary(db, study_id)
    except Exception as exc:                           # noqa: BLE001
        logger.warning("Исследование %d: сводка не собрана: %s", study_id, exc)
    if failed_configs:
        summary["failed_configs"] = failed_configs

    try:
        if error is not None:
            db.fail_run(study_id, error, result=summary)
        elif db.get_run_status(study_id) == "cancelled":
            summary["cancelled"] = True
            db.set_result(study_id, summary)
        else:
            db.finish_run(study_id, summary)
    except Exception as exc:                           # noqa: BLE001
        logger.error("Исследование %d: статус не записан: %s", study_id, exc)
        return

    # Таблицы пишутся ВСЕГДА (даже после сбоя/отмены) по тому, что успело
    # посчитаться; провенанс уже видит финальный статус.
    try:
        from .results import write_study_tables
        summary["tables"] = {k: str(v) for k, v
                             in write_study_tables(db, study_id, results_dir).items()}
        db.set_result(study_id, summary)               # дописываем пути к файлам
    except Exception as exc:                           # noqa: BLE001
        logger.warning("Исследование %d: таблицы не записаны: %s", study_id, exc)

    logger.info("Исследование %d завершено: конфигураций %s, элементов %s%s",
                study_id, summary.get("configs"), summary.get("items_done"),
                f", СБОЙ: {error}" if error else "")


def _study_progress(db, study_id, total, done, index) -> None:
    db.update_progress(study_id, {
        "configs_total": total, "configs_done": done, "current_index": index})


def iter_study_items(db, study_id: int):
    """Пройти все элементы (по документам) всех конфигураций исследования."""
    _, exps = db.list_runs(kind="experiment", parent_id=study_id, limit=1_000_000)
    for exp in exps:
        _, items = db.list_runs(
            kind="experiment_item", parent_id=exp["id"], limit=1_000_000)
        for item in items:
            yield item


def unstarted(plan, exps, items):
    """Missing assignments are neither failed requests nor scored observations."""
    ids = (plan.get("selection") or {}).get("ids")
    if not ids:
        return
    configs = {config_signature(c): (None, c) for c in plan.get("planned_configs", [])}
    for exp in exps:
        cfg = exp["config"]
        configs[config_signature(cfg)] = (exp["id"], cfg)
    observed = {(config_signature(item["config"]), item["publication_id"]) for item in items}
    for sig, (parent, cfg) in configs.items():
        for pub_id in ids:
            if (sig, pub_id) not in observed:
                yield dict(id=-1, status="unstarted", parent_id=parent, config=cfg, publication_id=pub_id)


def study_summary(db, study_id: int) -> dict:
    """Each assigned cell contributes once. Keep the highest item id on resume."""
    from .conditions import latest

    groups = {}
    items_total = items_done = 0
    items = list(iter_study_items(db, study_id))
    _, exps = db.list_runs(kind="experiment", parent_id=study_id, limit=1_000_000)
    study = db.get_run(study_id)
    plan = (study.get("config") or {}) if isinstance(study, dict) else {}
    for item, cfg, meta in latest(itertools.chain(items, unstarted(plan, exps, items))):
        items_total += int(item["status"] != "unstarted")
        cid = meta["condition_id"]
        g = groups.setdefault(cid, {
            "condition": cfg, "json": meta["condition_json"], "docs": set(), "repeats": set(),
            "errors": 0, "assigned": 0, "q": [], "iters": [], "early": [], "n": 0,
            "classes": {}, "z": {"lex": [], "sem": [], "comp": []}})
        g["assigned"] += 1
        g["docs"].add(item["publication_id"])
        g["repeats"].add(meta["repeat_index"])
        if item["status"] != "done":
            g["errors"] += int(item["status"] == "error")
            continue
        items_done += 1
        r = item.get("result") or {}
        g["n"] += 1
        if r.get("q") is not None:
            g["q"].append(r["q"])
        if r.get("iterations") is not None:
            g["iters"].append(r["iterations"])
        if r.get("reached_target") is not None:
            g["early"].append(r["reached_target"])
        cls = r.get("class")
        if cls:
            g["classes"][cls] = g["classes"].get(cls, 0) + 1
        z = r.get("z") or {}
        for axis in g["z"]:
            if z.get(axis) is not None:
                g["z"][axis].append(z[axis])

    rows = []
    for cid, g in sorted(groups.items()):
        cfg = g["condition"]
        terms = cfg.get("terms") or {}
        n = g["n"]
        diagnosed = sum(g["classes"].values())
        rows.append({
            "backend": cfg.get("backend") or "—", "model": cfg.get("model") or "—",
            "think": _think_label(cfg.get("think")), "num_ctx": _ctx_label(cfg.get("num_ctx")),
            "mode": mode_label(cfg), "n": n, "policy_version": cfg["policy_version"],
            "selection_strategy": cfg["selection_strategy"], "condition_id": cid,
            "condition_json": g["json"], "profile_id": cfg.get("profile_id"),
            "profile_revision": cfg["profile_revision"], "terms_method": terms.get("method"),
            "top_k": terms.get("top_k"), "t_max": cfg.get("t_max"),
            "max_generation_requests": cfg.get("max_generation_requests"),
            "assigned": g["assigned"], "completed": n, "diagnosed": diagnosed,
            "errors": g["errors"], "documents": len(g["docs"]),
            "repeat_indices": ",".join(map(str, sorted(g["repeats"]))),
            "mean_q": _mean(g["q"]),
            "share_c1": g["classes"].get("c1", 0) / diagnosed if diagnosed else None,
            "mean_z_lex": _mean(g["z"]["lex"]),
            "mean_z_sem": _mean(g["z"]["sem"]),
            "mean_z_comp": _mean(g["z"]["comp"]),
            "mean_iterations": _mean(g["iters"]),
            "share_early_stop": _mean(g["early"]),
        })

    return {
        "summary_version": 2,
        "assigned": sum(r["assigned"] for r in rows),
        "configs": len(exps),
        "items_total": items_total, "superseded": len(items) - items_total,
        "items_done": items_done,
        "rows": rows,
    }


def _think_label(value) -> str:
    """Метка оси размышления для сводки: вкл / выкл / — (по умолчанию KGS)."""
    if value is None:
        return "—"
    return "вкл" if value else "выкл"


def _ctx_label(value) -> str:
    """Метка оси контекстного окна: «макс» (None) либо размер в токенах."""
    return "макс" if value is None else str(value)


def _mean(xs) -> float | None:
    return sum(xs) / len(xs) if xs else None
