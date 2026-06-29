# Changelog — AutoRefer (чистая пересборка)

Краткие сводки изменений после каждого обновления (что создано / отредактировано).
Прежний changelog сохранён в `.old/CHANGELOG.md`.

## 2026-06-29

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
