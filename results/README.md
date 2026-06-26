# results/ — выгрузки новых экспериментов (Глава 4)

Новая рабочая папка для результатов факторного раннера (Фазы 3–5). НЕ путать с
историческими `KGS/results/` (старые прогоны) — те будут смигрированы/сопоставлены
через маппинг исторических имён (`shared/contracts/experiment.HISTORICAL_NAME_PATTERNS`).

Планируемая раскладка:
```
results/
  runs/         # сводные результаты прогонов: csv / parquet + json-траектории
  figures/      # рисунки Главы 4 (единый стиль)
  tables/       # таблицы в csv и LaTeX для вставки в диссертацию
```

Фактическая раскладка (создаётся раннером и регенерацией):
```
results/
  runs/<run_hash>/meta.json      # провенанс (spec + окружение + git-commit)
  runs/<run_hash>/results.jsonl  # по строке на документ (z, класс, Q, траектория)
  runs/index.jsonl
  tables/  summary_by_model_mode.{csv,tex}, class_distribution_by_mode.{csv,tex}
  figures/ q_by_mode.png, qt_dynamics.png, diagnostic_scatter.png, kwe_ablation.png
```

Регенерация одной командой:
```
python experiments/regenerate_chapter4.py --results-dir results --out-dir results
```

`runs/`, `figures/`, `tables/` — в `.gitignore` (генерируются, не версионируются).
Per-document расчёты в файлах; запись в БД (провенанс/результаты) — отдельный шаг (real-режим).
