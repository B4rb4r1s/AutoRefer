#!/usr/bin/env python3
"""CLI движка экспериментов (Фаза 3).

    python experiments/run_experiment.py <manifest.yaml> [--results-dir results] [--limit-docs N]

Раскрывает манифест E1–E5 в прогоны и исполняет их (по умолчанию dummy/CPU —
без GPU/БД). Идемпотентно: повторный запуск пропускает посчитанное;
прерывание/возобновление поддержано на уровне (прогон, документ).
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
                   help="Ограничить число документов корпуса (для smoke)")
    args = p.parse_args(argv)

    manifest = load_manifest(args.manifest)
    summary = run_experiment(
        manifest, results_dir=args.results_dir, limit_docs=args.limit_docs,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"\nГотово: прогонов={summary['n_runs']}, режимы={summary['modes']}, "
        f"записано={summary['n_results_written']}, пропущено={summary['n_skipped']} "
        f"→ {summary['results_dir']}/runs/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
