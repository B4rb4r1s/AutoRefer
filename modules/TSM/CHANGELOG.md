# Changelog — TSM

Формат: краткие записи по фазам (бриф §8). TSM пишется заново, чисто;
старый код — только справка (`.old/TSM/`).

## [0.5.3] — дашборд: эталон по классам, выбор профиля, «выбрать все»

- Эталонный график ОТ–АР: точки по классам + доля класса в легенде; размер точек —
  `figures.REF_MARKER_SIZE`.
- Дропдаун существующих профилей (`dd-profile-models`) → графики под профиль;
  калибровка/выбор — один callback `build_view` (ctx); `styling.metric_names_from_convention`.
- Кнопки «Выбрать все»/«Убрать все» для чекбоксов моделей. Тесты 8/8, сервер 200.

## [0.5.2] — ось сжатия: целевая длина + фикс единиц

- Фикс бага: `service.diagnose_texts`/`compute_metrics` уважают `compression_unit`
  профиля (раньше хардкод `chars`). Добавлены `metrics.compression_ratio_words`,
  `compression_ratio(unit)`, `word_count`.
- Опция целевой длины: `μ_comp = target_words/слов(оригинал)`, σ_comp из калибровки.
  Контракт (опц.): `/diagnose` `target_words`, `/diagnose/from-metrics` `target_comp_mean`;
  `diagnose_from_metrics(mu_comp_override=)`. UI: поле «Целевая длина» в «Ручном анализе».
- Обратно совместимо (поля необязательны). Тесты metrics 8/8, api 7/7.

## [0.5.1] — дашборд: доработки UI

- Раздельные кнопки «Калибровать»/«Показать модели»; «колонок» вне параметров калибровки.
- Сгруппированные сворачиваемые чекбоксы моделей (`styling.model_group`).
- Вкладка «Ядро и проба»: добавлен α + живой пересчёт q_thr/ν (`data.axis_thresholds`).
- Настраиваемый `h_lex` (деф. 1): `q_kernel`/`build_profile`/`CalibrateRequest`/UI.
- График эталонного распределения ОТ–АР (`figures.reference_distribution`); точка
  реферата на нём в «Ручном анализе». 3D — группировка по моделям (`scatter_3d(color_by)`).
- Q̄ и доля c1 в заголовках карточек и эталонного графика.
- Развёрнутая панель документа с разворачиваемыми текстами (`db.read_document_texts`).
- `data.calibrate`/`classify_df` (разнесены). test_dashboard 7/7; сервер index/layout 200.

## [0.5.0-phase5] — 2026-06-29 — Ф5: дашборд (Dash + Plotly)

Дашборд как часть TSM, отдельный порт 8050; переиспользует ядро, не дублируя математику.

### Добавлено / изменено
- `dashboard/` — `app.py` (3 вкладки), `figures.py` (density-сетка/формы ядра/проба/3D
  через `q_kernel`), `data.py` (живая калибровка `build_profile`+classify; пересчёт и
  перезапись метрик), `styling.py` (c1…c7, имена метрик, chars↔words), `__main__.py`.
- `db.py`: `read_metrics_dataframe`, `list_metric_names`, `list_models`,
  `read_text_pairs` (DSN-strict).
- `requirements-dashboard.txt`; Dockerfile `ARG WITH_DASHBOARD` + `EXPOSE 8050`;
  compose-сервис `tsm-dashboard`. Фикс сборки образа: `dash>=2.17,<3`+`plotly<6` в
  `requirements-dashboard.txt` (dash 4.x тянет `mcp`→`sse-starlette`→starlette 1.x,
  ломая fastapi 0.115) и точные `fastapi==0.115.0`+`starlette==0.38.6` в
  `requirements.txt`. Проверено реальной сборкой полного образа (import OK).
- `tests/test_dashboard.py` — 4/4 (без БД/браузера). Регрессия всех суит 42/42.

## [0.4.0-phase4] — 2026-06-29 — Ф4: API целиком

Эндпоинты диагностики/калибровки связаны с ядром, метриками и профилями.

### Добавлено / изменено
- `src/service.py` — нормализация z по профилю + `q_kernel.quality`/`classify`;
  метрики считаются конвенцией профиля (энкодер из `metric_convention`).
- `api.py` — `/diagnose`, `/diagnose/from-metrics`, `/calibrate` живые
  (404/422/400); запись метрик при обоих ID. version `0.4.0-phase4`.
- `metrics.bertscore_f1` — авто-резолв `num_layers` для моделей вне карты
  bert_score; `config.bertscore_num_layers` (override).
- `requirements-bertscore.txt` (torch, bert-score) + Dockerfile
  `ARG WITH_BERTSCORE`/`TORCH_INDEX_URL`.
- `tests/test_api_diagnose.py` (6/6) + `tests/test_bertscore_smoke.py` (2/2,
  реальный torch на rubert-tiny2). `docs/api/tsm.openapi.json` обновлён.

## [0.1.3-phase3] — 2026-06-29 — Ф3: калибровка

Реализован `src/calibration.py` (бриф §4); математика отделена от БД/метрик.

### Добавлено / изменено
- `calibration.py` (тело вместо скелета): `build_profile` (чистая математика —
  итеративное 3σ, p-значения нормальности, (μ,σ) с **опциональным** k-fold,
  **опциональный** бутстрэп-CI, пороги q_thr α-перцентиль, границы ν через
  `q_kernel.solve_nu_bounds`), оркестратор `calibrate` (БД→метрики→профиль→JSON).
- `db.py`: `read_calibration_pairs` — пары ОТ–АР строго по `DB_DSN`.
- `schemas.py`: `/calibrate` — убран `models`; добавлены `kfold` (деф. 5, <2 →
  plain) и `bootstrap` (деф. 0); `CalibrateResponse.method`.
- `tests/test_calibration.py` — 8/8 PASS на синтетике (k-fold/бутстрэп опц.,
  3σ-отсев, пороги/ν, round-trip + fail-fast). `docs/api/tsm.openapi.json` обновлён.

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
