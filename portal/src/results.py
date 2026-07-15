"""results.py — выгрузка результатов в CSV и сводные таблицы (бриф §8, §9).

Per-document итог (класс, Q, z по осям, тайминги) — простой переносимый CSV
(дружит и с БД, и с любой машиной; для диссертации). Все файлы — производные
от ``portal_runs``, поэтому регенерируются из БД в любой момент: после сбоя их
не нужно пересчитывать (`POST /api/studies/{id}/tables`).

Раскладка ``results/``::

    results/
      experiments/                     одиночные эксперименты (из консоли)
        experiment_<id>.csv
      study_<id>/                      исследование (факторный перебор §9)
        summary.csv|md|tex|json        агрегаты бэкенд×модель×режим
        items.csv                      ВСЕ документы ВСЕХ конфигураций (long format)
        configs.csv                    манифест: конфигурация → файл эксперимента
        provenance.json                полная запись прогона (см. ниже)
        experiments/
          experiment_<id>.csv          детализация по конфигурации

`items.csv` — главная таблица для анализа Главы 4: колонки конфигурации рядом с
результатом каждого документа, поэтому любая группировка делается одной строкой
в pandas, без склейки десятков файлов.

`provenance.json` делает каталог самодостаточным: дизайн и база конфигурации,
выборка и ТОЧНЫЕ id документов (фильтр source/tag со временем даст другой
набор), версия портала и снимок доступности сервисов на момент запуска, статусы
и тайминги, полная RunConfig каждой конфигурации с её сигнатурой и агрегатами,
карта файлов. По одному этому файлу прогон восстанавливается без обращения к БД.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from pathlib import Path


# ── Раскладка каталогов ──────────────────────────────────────────────────
def experiments_dir(results_dir: Path) -> Path:
    """Каталог одиночных экспериментов (запущенных не из исследования)."""
    return Path(results_dir) / "experiments"


def study_dir(results_dir: Path, study_id: int) -> Path:
    return Path(results_dir) / f"study_{study_id}"


def study_experiments_dir(results_dir: Path, study_id: int) -> Path:
    """Эксперименты исследования лежат внутри его каталога, а не вперемешку."""
    return study_dir(results_dir, study_id) / "experiments"

CSV_COLUMNS = [
    "run_id", "publication_id", "status", "class", "q",
    "z_lex", "z_sem", "z_comp", "model", "iterations", "stop_reason",
    "abstract_id", "n_keywords", "extract_s", "generate_s", "total_s", "error",
]


def build_rows(db, experiment_id: int) -> list[dict]:
    """Строки CSV из элементов эксперимента (в хронологическом порядке)."""
    _, items = db.list_runs(
        kind="experiment_item", parent_id=experiment_id, limit=1_000_000)
    rows = []
    for item in reversed(items):          # list_runs отдаёт id DESC → разворот
        r = item.get("result") or {}
        z = r.get("z") or {}
        t = r.get("timings") or {}
        rows.append({
            "run_id": item["id"],
            "publication_id": item["publication_id"],
            "status": item["status"],
            "class": r.get("class"),
            "q": r.get("q"),
            "z_lex": z.get("lex"),
            "z_sem": z.get("sem"),
            "z_comp": z.get("comp"),
            "model": r.get("model"),
            "iterations": r.get("iterations"),
            "stop_reason": r.get("stop_reason"),
            "abstract_id": r.get("abstract_id"),
            "n_keywords": len(r.get("keywords") or []),
            "extract_s": t.get("extract_s"),
            "generate_s": t.get("generate_s"),
            "total_s": t.get("total_s"),
            "error": item.get("error"),
        })
    return rows


def rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def experiment_csv(db, experiment_id: int) -> str:
    """CSV-текст результатов эксперимента (для HTTP-выгрузки без файла)."""
    return rows_to_csv(build_rows(db, experiment_id))


def write_experiment_csv(db, experiment_id: int, out_dir: Path) -> Path:
    """Записать CSV эксперимента в ЗАДАННЫЙ каталог и вернуть путь.

    Каталог выбирает вызывающий: исследование кладёт свои эксперименты в
    ``study_<id>/experiments/``, одиночный прогон — в ``results/experiments/``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"experiment_{experiment_id}.csv"
    path.write_text(experiment_csv(db, experiment_id), encoding="utf-8")
    return path


# ── Сводные таблицы исследования (бриф §8, §9) ───────────────────────────
# Агрегаты модель × режим экспортируются в переносимый CSV, а также в
# Markdown/LaTeX для диссертации; summary.json — машиночитаемый источник для
# регенерации рисунков Главы 4 в дашборде TSM / ноутбуке.

STUDY_COLUMNS = [
    "backend", "model", "mode", "n", "mean_q", "share_c1",
    "mean_z_lex", "mean_z_sem", "mean_z_comp",
    "mean_iterations", "share_early_stop",
]
_STUDY_HEADERS = {
    "backend": "Бэкенд",
    "model": "Модель", "mode": "Режим", "n": "N", "mean_q": "Q̄",
    "share_c1": "доля c1", "mean_z_lex": "z̄ lex", "mean_z_sem": "z̄ sem",
    "mean_z_comp": "z̄ comp", "mean_iterations": "итер.̄",
    "share_early_stop": "ранний стоп",
}


def _cell(value) -> str:
    return "" if value is None else str(value)


def study_rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=STUDY_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k)) for k in STUDY_COLUMNS})
    return buf.getvalue()


def study_rows_to_markdown(rows: list[dict]) -> str:
    head = "| " + " | ".join(_STUDY_HEADERS[c] for c in STUDY_COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in STUDY_COLUMNS) + " |"
    body = ["| " + " | ".join(_cell(r.get(c)) for c in STUDY_COLUMNS) + " |"
            for r in rows]
    return "\n".join([head, sep, *body]) + "\n"


def study_rows_to_latex(rows: list[dict]) -> str:
    # Текстовые столбцы (бэкенд/модель/режим) — влево, числовые — вправо.
    cols = "l l l " + " ".join("r" for _ in STUDY_COLUMNS[3:])
    lines = [r"\begin{tabular}{" + cols + "}", r"\hline",
             " & ".join(_STUDY_HEADERS[c] for c in STUDY_COLUMNS) + r" \\",
             r"\hline"]
    for r in rows:
        lines.append(" & ".join(_cell(r.get(c)) for c in STUDY_COLUMNS) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ── Плоские колонки конфигурации (для items.csv / configs.csv) ───────────
# Импорты study отложены внутрь функций: цепочка модулей замкнута
# (results ← experiments ← study ← results), на уровне модуля был бы цикл.

CONFIG_COLUMNS = [
    "backend", "model", "mode", "use_keywords", "use_feedback", "revise",
    "t_max", "profile_id", "terms_method", "top_k",
    "instruction", "fmt", "k", "temperature", "target_words",
]


def config_columns(cfg: dict) -> dict:
    """RunConfig → плоские колонки: провенанс рядом с результатом документа."""
    from .study import mode_label

    theta = cfg.get("theta0") or {}
    terms = cfg.get("terms") or {}
    return {
        "backend": cfg.get("backend"),
        "model": cfg.get("model"),
        "mode": mode_label(cfg),
        "use_keywords": cfg.get("use_keywords"),
        "use_feedback": cfg.get("use_feedback"),
        "revise": cfg.get("revise"),
        "t_max": cfg.get("t_max"),
        "profile_id": cfg.get("profile_id"),
        "terms_method": terms.get("method"),
        "top_k": terms.get("top_k"),
        "instruction": theta.get("instruction"),
        "fmt": theta.get("fmt"),
        "k": theta.get("k"),
        "temperature": theta.get("temperature"),
        "target_words": theta.get("target_words"),
    }


ITEM_COLUMNS = (
    ["study_id", "experiment_id", "config_sig"] + CONFIG_COLUMNS +
    ["run_id", "publication_id", "status", "class", "q",
     "z_lex", "z_sem", "z_comp", "iterations", "stop_reason", "reached_target",
     "abstract_id", "n_keywords", "extract_s", "generate_s", "total_s", "error"]
)


def study_item_rows(db, study_id: int) -> list[dict]:
    """Длинная таблица: строка = (конфигурация × документ) исследования.

    Конфигурацию берём из самого элемента — она сохраняется в нём при создании
    (провенанс §9), поэтому join с экспериментом не нужен.
    """
    from .study import config_signature, iter_study_items

    rows = []
    for item in iter_study_items(db, study_id):
        cfg = item.get("config") or {}
        r = item.get("result") or {}
        z = r.get("z") or {}
        t = r.get("timings") or {}
        rows.append({
            "study_id": study_id,
            "experiment_id": item["parent_id"],
            "config_sig": config_signature(cfg),
            **config_columns(cfg),
            "run_id": item["id"],
            "publication_id": item["publication_id"],
            "status": item["status"],
            "class": r.get("class"),
            "q": r.get("q"),
            "z_lex": z.get("lex"),
            "z_sem": z.get("sem"),
            "z_comp": z.get("comp"),
            "iterations": r.get("iterations"),
            "stop_reason": r.get("stop_reason"),
            "reached_target": r.get("reached_target"),
            "abstract_id": r.get("abstract_id"),
            "n_keywords": len(r.get("keywords") or []),
            "extract_s": t.get("extract_s"),
            "generate_s": t.get("generate_s"),
            "total_s": t.get("total_s"),
            "error": item.get("error"),
        })
    rows.sort(key=lambda x: (x["experiment_id"] or 0, x["run_id"]))
    return rows


CONFIGS_MANIFEST_COLUMNS = (
    ["experiment_id", "config_sig", "status"] + CONFIG_COLUMNS +
    ["n", "failed", "mean_q", "share_c1", "csv"]
)


def study_config_rows(db, study_id: int) -> list[dict]:
    """Манифест конфигураций: какой файл эксперимента какому набору отвечает."""
    from .study import config_signature

    _, exps = db.list_runs(kind="experiment", parent_id=study_id, limit=1_000_000)
    rows = []
    for exp in sorted(exps, key=lambda e: e["id"]):
        cfg = exp.get("config") or {}
        res = exp.get("result") or {}
        rows.append({
            "experiment_id": exp["id"],
            "config_sig": config_signature(cfg),
            "status": exp["status"],
            **config_columns(cfg),
            "n": res.get("count"),
            "failed": res.get("failed"),
            "mean_q": res.get("mean_q"),
            "share_c1": res.get("share_c1"),
            "csv": f"experiments/experiment_{exp['id']}.csv",
        })
    return rows


def _rows_to_csv(rows: list[dict], columns: list[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k)) for k in columns})
    return buf.getvalue()


def study_items_csv(db, study_id: int) -> str:
    return _rows_to_csv(study_item_rows(db, study_id), ITEM_COLUMNS)


def study_configs_csv(db, study_id: int) -> str:
    return _rows_to_csv(study_config_rows(db, study_id), CONFIGS_MANIFEST_COLUMNS)


# ── Выгрузка произвольного набора прогонов (страница «Данные») ───────────
RUNS_EXPORT_COLUMNS = (
    ["run_id", "kind", "parent_id", "status", "publication_id"] + CONFIG_COLUMNS +
    ["class", "q", "z_lex", "z_sem", "z_comp", "iterations", "stop_reason",
     "abstract_id", "mean_q", "share_c1", "items_done", "error",
     "created_at", "started_at", "finished_at"]
)


def runs_export_csv(rows: list[dict]) -> str:
    """Выделенные прогоны → CSV.

    Виды прогонов разнородны (документ / эксперимент / исследование), поэтому
    таблица объединяет поля результата документа (класс, Q, z) и агрегата
    (mean_q, доля c1, число элементов) — заполнено то, что применимо.
    """
    out = []
    for row in rows:
        cfg = row.get("config") or {}
        # У исследования конфигурация обёрнута провенансом {base, design, …}.
        run_cfg = cfg.get("base") if "base" in cfg else cfg
        r = row.get("result") or {}
        z = r.get("z") or {}

        def _ts(value):
            return value.isoformat() if hasattr(value, "isoformat") else value

        out.append({
            "run_id": row["id"],
            "kind": row["kind"],
            "parent_id": row.get("parent_id"),
            "status": row["status"],
            "publication_id": row.get("publication_id"),
            **config_columns(run_cfg if isinstance(run_cfg, dict) else {}),
            "class": r.get("class"),
            "q": r.get("q"),
            "z_lex": z.get("lex"),
            "z_sem": z.get("sem"),
            "z_comp": z.get("comp"),
            "iterations": r.get("iterations"),
            "stop_reason": r.get("stop_reason"),
            "abstract_id": r.get("abstract_id"),
            "mean_q": r.get("mean_q"),
            "share_c1": r.get("share_c1"),
            "items_done": r.get("items_done") or r.get("count"),
            "error": row.get("error"),
            "created_at": _ts(row.get("created_at")),
            "started_at": _ts(row.get("started_at")),
            "finished_at": _ts(row.get("finished_at")),
        })
    return _rows_to_csv(out, RUNS_EXPORT_COLUMNS)


# ── Провенанс исследования (§9) ──────────────────────────────────────────
# Полная запись: ЧТО запускали (дизайн, база, выборка), ЧЕМ (версия портала,
# снимок сервисов), НАД ЧЕМ (точные id документов), ЧТО получилось (сводка,
# агрегаты по конфигурациям) и ГДЕ какой файл. Каталог исследования
# самодостаточен: по одному provenance.json прогон восстанавливается целиком,
# без обращения к БД.

def study_provenance(db, study_id: int, summary: dict | None = None,
                     items: list[dict] | None = None) -> dict:
    """Собрать провенанс исследования.

    ``summary``/``items`` можно передать готовыми (их уже считает
    `write_study_tables`) — иначе они будут прочитаны из БД заново.
    """
    from .study import config_signature, study_summary

    row = db.get_run(study_id)
    if row is None:
        raise ValueError(f"Исследование {study_id} не найдено")
    stored = row.get("config") or {}          # провенанс, записанный при запуске
    result = row.get("result") or {}
    if summary is None:
        summary = study_summary(db, study_id)
    if items is None:
        items = study_item_rows(db, study_id)

    _, exps = db.list_runs(kind="experiment", parent_id=study_id, limit=1_000_000)
    configs = []
    for exp in sorted(exps, key=lambda e: e["id"]):
        cfg = exp.get("config") or {}
        res = exp.get("result") or {}
        configs.append({
            "experiment_id": exp["id"],
            "config_sig": config_signature(cfg),
            "status": exp["status"],
            "config": cfg,                     # полная RunConfig конфигурации
            "aggregates": {k: res.get(k) for k in (
                "count", "failed", "mean_q", "share_c1", "mean_iterations",
                "share_early_stop", "by_class")},
            "error": exp.get("error"),
            "csv": f"experiments/experiment_{exp['id']}.csv",
        })

    # Точные документы выборки: фильтры (source/tag/limit) со временем дают
    # другой набор, поэтому для воспроизводимости фиксируем сами id.
    doc_ids = sorted({r["publication_id"] for r in items
                      if r.get("publication_id") is not None})

    return {
        "study_id": study_id,
        "status": row["status"],
        "error": row.get("error"),
        "created_at": _iso(row.get("created_at")),
        "started_at": _iso(row.get("started_at")),
        "finished_at": _iso(row.get("finished_at")),
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "portal_version": stored.get("portal_version"),
        "services_at_launch": stored.get("services"),
        "design": stored.get("design"),
        "base": stored.get("base"),
        "selection": stored.get("selection"),
        "grid_size": stored.get("grid_size"),
        "failed_configs": result.get("failed_configs"),
        "documents": {"count": len(doc_ids), "ids": doc_ids},
        "summary": summary,
        "configs": configs,
        "files": {
            "summary": ["summary.csv", "summary.md", "summary.tex", "summary.json"],
            "items": "items.csv",
            "configs": "configs.csv",
            "experiments": "experiments/experiment_<id>.csv",
        },
    }


def _iso(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


def write_study_tables(db, study_id: int, results_dir: Path) -> dict:
    """Все сводки исследования на диск: summary.* + items/configs + провенанс.

    Импорт study отложен внутрь функции: results ↔ study используют друг друга
    (study зовёт запись таблиц, results читает сводку study).
    """
    from .study import study_summary

    # Считаем по одному разу и переиспользуем: сводка и элементы нужны и
    # таблицам, и провенансу.
    summary = study_summary(db, study_id)
    items = study_item_rows(db, study_id)
    rows = summary["rows"]
    out_dir = study_dir(results_dir, study_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "csv": out_dir / "summary.csv",
        "markdown": out_dir / "summary.md",
        "latex": out_dir / "summary.tex",
        "json": out_dir / "summary.json",
        "items": out_dir / "items.csv",
        "configs": out_dir / "configs.csv",
        "provenance": out_dir / "provenance.json",
    }
    paths["csv"].write_text(study_rows_to_csv(rows), encoding="utf-8")
    paths["markdown"].write_text(study_rows_to_markdown(rows), encoding="utf-8")
    paths["latex"].write_text(study_rows_to_latex(rows), encoding="utf-8")
    paths["json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["items"].write_text(_rows_to_csv(items, ITEM_COLUMNS), encoding="utf-8")
    paths["configs"].write_text(study_configs_csv(db, study_id), encoding="utf-8")
    paths["provenance"].write_text(
        json.dumps(study_provenance(db, study_id, summary=summary, items=items),
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    return paths
