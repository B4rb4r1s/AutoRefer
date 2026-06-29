# Changelog — AutoRefer (чистая пересборка)

Краткие сводки изменений после каждого обновления (что создано / отредактировано).
Прежний changelog сохранён в `.old/CHANGELOG.md`.

## 2026-06-29

### TSM · Ф4 — API целиком (живые эндпоинты)
- **Создан** `modules/TSM/src/service.py` — композиция диагностики: нормализация
  z по профилю + `q_kernel.quality`/`classify`. Метрики считаются **конвенцией
  профиля** (энкодер из `metric_convention`!), иначе z несопоставим с калибровкой.
- **`api.py`:** `/diagnose`, `/diagnose/from-metrics`, `/calibrate` — живые
  (404 — нет профиля; 422 — не откалиброван; 400 — калибровка без БД); запись
  метрик при наличии обоих ID. version `0.4.0-phase4`, OpenAPI обновлён.
- **`metrics.bertscore_f1`:** авто-резолв `num_layers` для моделей вне карты
  bert_score (+ `config.bertscore_num_layers`).
- **Тяжёлые зависимости:** `requirements-bertscore.txt` (torch, bert-score) +
  Dockerfile `ARG WITH_BERTSCORE`/`TORCH_INDEX_URL` (по умолчанию выкл — образ лёгкий).
- **Тесты:** `test_api_diagnose.py` (6/6, BERTScore подменён) и
  `test_bertscore_smoke.py` (2/2, **реальный torch** на rubert-tiny2; без torch —
  SKIP). Локально 38/38 + 2 heavy. Реальная проверка: bertscore_f1=0.7872,
  сквозной /diagnose отработал.

### TSM · Ф3 — калибровка
- **Реализован** `modules/TSM/src/calibration.py` (бриф §4): чистая
  `build_profile` (итеративное 3σ → нормальность по Шапиро/Д’Агостино → (μ,σ) с
  **опциональным** k-fold → **опциональный** бутстрэп-CI → пороги q_thr
  α-перцентиль и границы ν через `q_kernel.solve_nu_bounds`) + серверный
  оркестратор `calibrate` (чтение ОТ–АР из БД, метрики, запись `text_vs_author`,
  сохранение профиля).
- **`db.read_calibration_pairs`** — чтение пар ОТ–АР строго по `DB_DSN`.
- **Контракт `/calibrate`:** убран неиспользуемый `models`; добавлены `kfold`
  (по умолчанию 5; <2 → обычные mean/std) и `bootstrap` (0 → без CI); в ответе —
  `method`. OpenAPI переэкспортирован.
- **Создан** `modules/TSM/tests/test_calibration.py` — **8/8 PASS** на синтетике:
  восстановление μ/σ, k-fold вкл/выкл, бутстрэп вкл/выкл, отсев 3σ, валидность
  порогов/ν, нормальность, round-trip профиля с fail-fast.

### TSM · Ф2 — базовые метрики
- **Реализован** `modules/TSM/src/metrics.py` (по брифу §3): `rouge_l_precision`
  (ROUGE-L precision по леммам pymorphy3, LCS в лоб, без `rouge_score`),
  `compression_ratio_chars` (сжатие по символам), `bertscore_f1` (F1,
  конфигурируемые энкодер/устройство, ленивый импорт `torch`/`bert_score`),
  `compute_metrics` → `RawMetrics`. Запись в БД — через готовый
  `db.MetricsWriter.write_base_metrics`.
- **Создан** `modules/TSM/tests/test_metrics.py` — **7/7 PASS** (lex/comp локально;
  BERTScore подменяется, torch не требуется): тождество ROUGE-L=1, эффект
  лемматизации, пустой реферат, сжатие, сборка `compute_metrics`.

### TSM · Ф1 — логическое ядро `q_kernel`
- **Реализован** `modules/TSM/src/q_kernel.py` (по брифу §2): `sigmoid`, `g`
  (асимметрия), `phi` (Φ), покомпонентные `q` (`q_align` = разность
  g-преобразованных z), `Q` (равные веса 0.25×4), `solve_nu_bounds` (два корня
  Φ=q_thr методом Брента), `classify` (приоритет c1…c7), `z_score`.
- **Создан** `modules/TSM/tests/test_q_kernel.py` — приёмка §2, **8/8 PASS**:
  Q=1 при z=0; симметрия h=1 / асимметрия h=2 (g(2,2,2)≈1); ровно два корня
  порога; таблица классов и приоритет.

### TSM · Ф0 — каркас сервиса и контракт (Gate)
- **Создан** `modules/TSM/` (чистая пересборка с нуля; старый код — `.old/TSM/`).
- **src:** `config`, `schemas`, `profile` (JSON + fail-fast конвенции),
  `db` (запись метрик строго по `DB_DSN`, без remote-first), `api`
  (FastAPI; `/health`, `/profiles` рабочие; `/diagnose*`, `/calibrate` → 501);
  скелеты `metrics`, `calibration`.
- **Создано:** `tests/test_contracts.py` (9/9 PASS), `scripts/export_openapi.py`
  → `docs/api/tsm.openapi.json`, `Dockerfile`, `docker-compose.yaml` (автономный
  стенд), `README.md`, `requirements.txt`, `CHANGELOG.md`.
- **Решения контракта:** опциональные `publication_id`+`abstract_id` (запись
  метрик только при обоих, иначе расчёт в памяти); профили — JSON-файлы;
  `/calibrate` по фильтру корпуса (по умолчанию `source="480"`).
