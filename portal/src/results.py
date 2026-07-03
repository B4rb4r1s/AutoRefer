"""results.py — выгрузка результатов эксперимента в CSV (бриф §8).

Per-document итог (класс, Q, z по осям, тайминги) — простой переносимый CSV в
``results/`` (дружит и с БД, и с любой машиной; для диссертации). Строки берутся
из ``portal_runs`` (элементы эксперимента), поэтому CSV регенерируется из БД в
любой момент — даже после перезапуска портала.
"""

from __future__ import annotations

import csv
import io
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
