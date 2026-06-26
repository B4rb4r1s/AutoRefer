"""Экспорт сводных таблиц Главы 4 в CSV и LaTeX (Фаза 5)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_table(df: pd.DataFrame, name: str, out_dir: str | Path,
                caption: str = "", label: str = "") -> tuple[Path, Path]:
    """Пишет df в `<out_dir>/<name>.csv` и `<out_dir>/<name>.tex`. Возвращает пути."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{name}.csv"
    tex_path = out / f"{name}.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8")

    try:
        latex = df.to_latex(
            index=False, escape=True,
            caption=caption or name, label=label or f"tab:{name}",
            longtable=False,
        )
    except Exception:  # noqa: BLE001 — на случай отсутствия опц. зависимостей
        latex = df.to_latex(index=False)
    tex_path.write_text(latex, encoding="utf-8")
    return csv_path, tex_path
