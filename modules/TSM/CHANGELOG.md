# Changelog — TSM

Формат: краткие записи по фазам (бриф §8). TSM пишется заново, чисто;
старый код — только справка (`.old/TSM/`).

## [0.1.2-phase2] — 2026-06-29 — Ф2: базовые метрики

Реализован `src/metrics.py` (бриф §3); расчёт и запись в БД разнесены.

### Добавлено / изменено
- `metrics.py` (тело вместо скелета): `rouge_l_precision` (ROUGE-L precision по
  леммам pymorphy3, LCS в лоб; направление: оригинал=reference, реферат=candidate,
  precision = LCS/|реферат|), `compression_ratio_chars` (по символам),
  `bertscore_f1` (F1, конфигурируемые энкодер/устройство, ленивый импорт
  `bert_score`/`torch`), `compute_metrics` → `RawMetrics`.
- `tests/test_metrics.py` — 7/7 PASS (lex/comp локально; BERTScore подменён).

## [0.1.1-phase1] — 2026-06-29 — Ф1: логическое ядро q_kernel

Реализована вся математика §2 в одном файле `src/q_kernel.py`.

### Добавлено / изменено
- `q_kernel.py` (тело вместо скелета): `sigmoid`, `g`, `phi`, `component_scores`
  (`q_align` = разность g-преобразованных z), `combine_q`/`quality` (равные веса
  0.25×4), `solve_nu_bounds` (два корня Φ=q_thr, метод Брента), `classify`
  (приоритет c1…c7), `z_score`.
- `tests/test_q_kernel.py` — приёмка §2 (8/8 PASS): Q=1 при z=0; симметрия h=1
  и асимметрия h=2 (g(2,2,2)≈1, т.е. штраф как |z|=1); ровно два корня порога;
  таблица классов и приоритет.

## [0.1.0-phase0] — 2026-06-29 — Ф0: каркас + контракт (Gate)

Каркас сервиса без тяжёлой логики. Контракт `/diagnose` зафиксирован
(на него опирается второй бриф KGS).

### Добавлено
- Структура `modules/TSM/` (src / tests / scripts / profiles / docs / Docker).
- `config.py` — настройки (энкодер, устройство, h_x/β/α, метрическая
  конвенция, `DB_DSN`, порт 8020) на pydantic-settings.
- `schemas.py` — pydantic-контракт всех эндпоинтов (минимум полей, §5).
- `profile.py` — схема профиля §4, save/load JSON, **fail-fast** проверка
  полноты метрической конвенции и совпадения энкодера.
- `db.py` — запись метрик в `similarity_metrics` **строго по `DB_DSN`**
  (не переиспускаем remote-first соединение `data/db.py` → не пишем в живую БД).
- `api.py` — FastAPI: `/health`, `/profiles`, `/profiles/{id}` рабочие;
  `/diagnose`, `/diagnose/from-metrics`, `/calibrate` → `501`. Живой Swagger.
- `q_kernel.py` / `metrics.py` / `calibration.py` — **скелеты** с сигнатурами и
  формулами; тела в Ф1 / Ф2 / Ф3.
- `scripts/export_openapi.py` → `docs/api/tsm.openapi.json`.
- `tests/test_contracts.py` — контрактные тесты (health, состав OpenAPI,
  алиас `class`, round-trip профиля, fail-fast, 501, правило «оба ID или ни
  одного»). Запуск как plain-скрипт (pytest в venv нет).
- `Dockerfile` + `docker-compose.yaml` — автономный стенд: сервис + одноразовый
  postgres из `data/schema.sql` + миграций; устройство через `BERTSCORE_DEVICE`.

### Решения Ф0
- Объём прохода — только Ф0 (Gate перед Ф1).
- `/diagnose`: необязательные `publication_id`+`abstract_id`; запись метрик —
  только когда переданы оба, иначе расчёт в памяти без записи.
- Профили — JSON-файлы (схему БД не трогаем).
- Отклонения от старого ядра (следуем брифу §2): `q_align` = разность
  g-преобразованных z; единый глобальный `β=2`. Числа изменятся — ожидаемо.
