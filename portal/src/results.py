"""results.py — выгрузка результатов эксперимента в CSV (бриф §8).

Per-document итог (класс, Q, z по осям, тайминги) — простой переносимый CSV в
``results/`` (дружит и с БД, и с любой машиной; для диссертации). Строки берутся
из ``portal_runs`` (элементы эксперимента), поэтому CSV регенерируется из БД в
любой момент — даже после перезапуска портала.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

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


def write_experiment_csv(db, experiment_id: int, results_dir: Path) -> Path:
    """Записать CSV в results/ и вернуть путь."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"experiment_{experiment_id}.csv"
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


def write_study_tables(db, study_id: int, results_dir: Path) -> dict:
    """Сводка модель × режим → CSV/Markdown/LaTeX + summary.json в results/.

    Импорт study отложен внутрь функции: results ↔ study используют друг друга
    (study зовёт запись таблиц, results читает сводку study).
    """
    from .study import study_summary

    summary = study_summary(db, study_id)
    rows = summary["rows"]
    out_dir = Path(results_dir) / f"study_{study_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "csv": out_dir / "summary.csv",
        "markdown": out_dir / "summary.md",
        "latex": out_dir / "summary.tex",
        "json": out_dir / "summary.json",
    }
    paths["csv"].write_text(study_rows_to_csv(rows), encoding="utf-8")
    paths["markdown"].write_text(study_rows_to_markdown(rows), encoding="utf-8")
    paths["latex"].write_text(study_rows_to_latex(rows), encoding="utf-8")
    paths["json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths
