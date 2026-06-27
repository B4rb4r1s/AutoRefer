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
import os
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
    p.add_argument("--kgs-url", default=None,
                   help="URL сервиса KGS (иначе env KGS_URL или http://kgs:8010). "
                        "С хоста обычно http://localhost:8010")
    p.add_argument("--kwe-url", default=None,
                   help="URL сервиса KWE (иначе env KWE_URL или http://kwe:8008). "
                        "С хоста обычно http://localhost:8008")
    args = p.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.real:
        manifest.dummy = False
    # Адреса сервисов: флаг > env > дефолт. Дефолт (kgs/kwe) — docker-внутренний,
    # с хоста НЕ резолвится (Temporary failure in name resolution).
    if args.kgs_url:
        os.environ["KGS_URL"] = args.kgs_url
    if args.kwe_url:
        os.environ["KWE_URL"] = args.kwe_url
    results_dir = Path(args.results_dir).resolve()

    if not manifest.dummy:
        kgs = os.getenv("KGS_URL", "http://kgs:8010")
        kwe = os.getenv("KWE_URL", "http://kwe:8008")
        print(f"Реальный режим — KGS={kgs}  KWE={kwe}")
        if "//kgs:" in kgs or "//kwe:" in kwe:
            print("⚠  Адреса по умолчанию (kgs/kwe) работают только ВНУТРИ docker-сети. "
                  "С хоста задайте --kgs-url/--kwe-url (обычно http://localhost:8010 и "
                  "http://localhost:8008) или env KGS_URL/KWE_URL.")

    try:
        summary = run_experiment(
            manifest, results_dir=results_dir,
            limit_docs=args.limit_docs, force=args.force,
        )
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        print(f"\n✖ Прогон прерван: {type(e).__name__}: {msg}", file=sys.stderr)
        low = msg.lower()
        if any(s in low for s in ("name resolution", "connect", "refused", "timed out")):
            print("  KGS/KWE недоступны по указанным URL. Проверьте, что сервисы запущены, "
                  "и задайте --kgs-url/--kwe-url (с хоста обычно http://localhost:8010 и "
                  "http://localhost:8008).", file=sys.stderr)
        print("  Уже посчитанные документы сохранены — повторный запуск продолжит с места обрыва.",
              file=sys.stderr)
        return 1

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
