#!/usr/bin/env python3
"""CLI движка экспериментов (Фаза 3).

    python experiments/run_experiment.py <manifest.yaml> [--results-dir DIR]
        [--limit-docs N] [--real] [--force]

Раскрывает манифест E1–E5 в прогоны и исполняет их. Исполнитель — по
`manifest.dummy` (или `--real`): dummy = синтетика/CPU (встроенный корпус из
2 документов, без генерации); real = реальные KWE/KGS + корпус из БД по тэгу.
Идемпотентно: повторный запуск ПРОПУСКАЕТ уже посчитанное (см. `--force`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.contracts.experiment import ExperimentManifest  # noqa: E402

from experiments.runner.orchestrator import run_experiment  # noqa: E402


def load_manifest(path: str | Path) -> ExperimentManifest:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return ExperimentManifest(**data)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AutoRefer experiment runner (E1–E5)")
    p.add_argument("manifest", help="Путь к YAML-манифесту эксперимента")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"),
                   help="Каталог результатов (по умолчанию ./results)")
    p.add_argument("--limit-docs", type=int, default=None,
                   help="Ограничить число документов корпуса")
    p.add_argument("--real", action="store_true",
                   help="Реальная генерация (KWE/KGS + корпус из БД); переопределяет dummy")
    p.add_argument("--force", action="store_true",
                   help="Пересчитать уже посчитанные прогоны (а не пропускать)")
    args = p.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.real:
        manifest.dummy = False
    results_dir = Path(args.results_dir).resolve()

    summary = run_experiment(
        manifest, results_dir=results_dir,
        limit_docs=args.limit_docs, force=args.force,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    mode = "dummy (синтетика, без генерации)" if manifest.dummy else "real (KWE/KGS + БД)"
    print(f"\nИсполнитель: {mode}  |  документов в корпусе: {summary['n_docs']}")
    print(f"Готово: прогонов={summary['n_runs']}, записано={summary['n_results_written']}, "
          f"пропущено={summary['n_skipped']}")
    print(f"Результаты: {results_dir}/runs/")
    if manifest.dummy:
        print("ℹ  dummy=true: синтетический корпус (2 документа), реальной генерации НЕТ. "
              "Для реального прогона уберите `dummy: true` в манифесте или добавьте --real "
              "(нужны запущенные KWE/KGS и доступная БД).")
    if summary["n_results_written"] == 0 and summary["n_skipped"] > 0:
        print("ℹ  Всё пропущено — это идемпотентность (уже посчитано ранее в этом "
              "results-dir). Добавьте --force, чтобы пересчитать.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
