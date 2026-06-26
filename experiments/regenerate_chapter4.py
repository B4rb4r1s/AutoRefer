#!/usr/bin/env python3
"""Регенерация сводных таблиц и рисунков Главы 4 одной командой (Фаза 5).

    python experiments/regenerate_chapter4.py [--results-dir results] [--out-dir results]

Читает выгрузки раннера (`<results>/runs/*/results.jsonl`), строит сводки
`model × mode` и распределения классов, экспортирует таблицы (CSV + LaTeX) в
`<out>/tables/` и рисунки (PNG, единый стиль) в `<out>/figures/`.

Приёмка Ф5: одна команда регенерирует все сводные таблицы и рисунки Главы 4
из хранилища результатов.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.analysis import (  # noqa: E402
    aggregate_by_model_mode,
    class_distribution,
    load_run_results,
    trajectory_long,
)
from experiments.analysis import figures as figs  # noqa: E402
from experiments.analysis.tables import write_table  # noqa: E402


def regenerate(results_dir: str | Path, out_dir: str | Path) -> dict:
    """Строит все таблицы и рисунки Главы 4. Возвращает список созданных файлов."""
    df = load_run_results(results_dir)
    if df.empty:
        raise SystemExit(
            f"Нет результатов в {Path(results_dir) / 'runs'}. Сначала запустите "
            f"experiments/run_experiment.py <manifest.yaml>."
        )

    tables_dir = Path(out_dir) / "tables"
    figures_dir = Path(out_dir) / "figures"
    produced: list[str] = []

    # ── Таблицы ───────────────────────────────────────────────────────
    agg = aggregate_by_model_mode(df)
    c, t = write_table(agg, "summary_by_model_mode", tables_dir,
                       caption="Сводка качества по моделям и режимам E1–E5")
    produced += [str(c), str(t)]

    cls = class_distribution(df)
    if not cls.empty:
        c, t = write_table(cls, "class_distribution_by_mode", tables_dir,
                           caption="Доли диагностических классов c1–c7 по режимам")
        produced += [str(c), str(t)]

    # ── Рисунки ───────────────────────────────────────────────────────
    figures_dir.mkdir(parents=True, exist_ok=True)
    traj = trajectory_long(df)
    produced.append(str(figs.fig_q_by_mode(df, figures_dir / "q_by_mode.png")))
    produced.append(str(figs.fig_qt_dynamics(traj, figures_dir / "qt_dynamics.png")))
    produced.append(str(figs.fig_diagnostic_scatter(df, figures_dir / "diagnostic_scatter.png")))
    produced.append(str(figs.fig_kwe_ablation(agg, figures_dir / "kwe_ablation.png")))

    return {"n_rows": len(df), "n_runs": df["run_hash"].nunique(),
            "modes": sorted(df["mode"].unique().tolist()),
            "tables_dir": str(tables_dir), "figures_dir": str(figures_dir),
            "produced": produced, "summary": agg}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Regenerate Chapter 4 tables & figures")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args(argv)

    res = regenerate(args.results_dir, args.out_dir)
    print(f"Записей: {res['n_rows']} | прогонов: {res['n_runs']} | режимы: {res['modes']}")
    print("\nСводка model × mode:")
    print(res["summary"].to_string(index=False))
    print(f"\nСоздано файлов: {len(res['produced'])}")
    print(f"  таблицы → {res['tables_dir']}/")
    print(f"  рисунки → {res['figures_dir']}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
