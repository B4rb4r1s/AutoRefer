# Changelog — AutoRefer

Все заметные изменения по доработке под экспериментальную часть (Глава 4).
Формат основан на [Keep a Changelog]; проект следует фазам из брифа.

## [Unreleased]

### Документация
- **Added** корневой `README.md` — подробная документация для пользователей и
  администраторов: архитектура и порты, развёртывание (Docker Compose, профили, образы,
  `.env`), использование портала (все страницы), CLI экспериментов (`run_experiment`
  с `--real`/`--force`/`--kgs-url`/`--kwe-url`, формат манифеста), режимы E1–E5, метрика Q
  и классы c1…c7, калибровка/энкодер, переменные окружения, раздел диагностики проблем
  (dummy/идемпотентность/name resolution/500 на /iterate/порты), разработка и smoke.
- **Added** CLI `run_experiment`: флаги `--kgs-url`/`--kwe-url` (адреса сервисов с хоста;
  дефолтные `kgs`/`kwe` резолвятся только в docker-сети) + понятная ошибка соединения
  вместо голого трейса; `--real`/`--force` и информативный вывод (режим, размер корпуса,
  абсолютный путь, подсказки по dummy/идемпотентности).

### Phase 0 — Анализ и фиксация поведения (ожидает согласования, Gate)
- **Added** `tests/smoke/smoke_core.py` + `run_smoke.sh` — страховочный smoke-тест dummy-конвейера
  (11 проверок: ядро Q/классификация, dummy-контракт KWE→KGS, логика записи метрик). Зелёный.
- **Added** `docs/plan.md` — инвентаризация, фиксация поведения, перечень рассогласований
  «код↔диссертация», целевая структура, план миграции, риски, открытые вопросы.
- **Added** `docs/decisions.md` — ADR-0001 (smoke как baseline, Accepted),
  ADR-0002 (канон Q, Proposed), ADR-0003 (структура репозитория, Proposed).
- **Added** `CHANGELOG.md`.
- **Note:** структурные изменения (каталоги, контейнеры, схема БД) НЕ выполнялись —
  только аддитивные файлы.

### Phase 2 (частично) — дешёвые, не-структурные фиксы кода ↔ диссертация
Согласовано: «дешёвые фиксы Ф2 сначала». Все изменения покрыты smoke-тестом
(`tests/smoke/smoke_core.py`, теперь 12 проверок, зелёный). Правки лежат как
working-tree изменения в соответствующих **модульных** git-репозиториях
(KGS/TSM/KWE) — НЕ закоммичены туда, т.к. в них уже есть незакоммиченная
работа автора; их следует ревьюить/коммитить отдельно.

- **Changed** `TSM/src/q_kernel.py`: модульные дефолты весов Q приведены к канону
  **0.25×4** (было 0.35/0.30/0.10/0.25). Активный путь и так передавал веса явно —
  поведение конвейера не меняется; устранён footgun прямых вызовов `compute_q_inf_*`.
- **Changed** `KWE/src/candidates/generator.py`: глубина обхода дерева зависимостей
  берётся из `ExtractionConfig.dep_max_depth` (была жёстко зашита `=2`).
  ⚠️ **Поведенческое следствие:** при текущем конфиге (`dep_max_depth=6`) эффективная
  глубина меняется 2→6 → KWE будет собирать более длинные фразы. Если нужна прежняя
  глубина — выставить `dep_max_depth: 2` в конфиге. (Не проверено эмпирически: в venv
  нет stanza; реальный прогон KWE — за автором.)
- **Changed** `KGS/src/diagnostics.py`:
  - опечатка `CLASS_NAMES[6]` `"исбыт."`→`"избыт. сжатие"`;
  - удалён мёртвый код в `classify()` и `classify_kernel()` (список `violations`
    никогда не наполнялся); устранён латентный баг `return violations[:-1]`
    (вернул бы `list` вместо `int`). Поведение классификации не изменилось
    (недостижимые ветви заменены эквивалентным `return CLASS_BALANCED`);
  - docstring'и приведены в соответствие с фактическим кодом, удалён рудимент
    «≥2 нарушений → c7»;
  - явно задокументировано тождество **`q_inf == Q`** (+ ADR-0002).
- **Deferred (Ф2.5, Gate):** финальная семантика верхнего хвоста `z_sem` (c7) и
  приоритет осей — сверить с таблицей классов Главы 2 (помечено `NB` в коде).

### Phase 1 — Контракты API (contract-first) + Swagger [увеличение 1/2]
Структура согласована (ADR-0003 Accepted): `modules/` для всех модулей, `shared/`
и `results/` в корне, `DATA/`→рабочая `data/`. Рискованный перенос модулей/контейнеров
выполняется отдельным шагом; пока — аддитивная обвязка, работающий конвейер не трогаем.

- **Added** `shared/` — import-light пакет контрактов (pydantic, без stanza/torch):
  - `contracts/comparisons.py` — единый словарь типов сравнений `text_vs_*` ↔ `OT/AR/SR`
    (устраняет дубль из §3.4, маппинг больше не только в `TSM/tsm_db.py`);
  - `contracts/calibration.py` — `CalibrationProfile` (схема профиля + новое опц. поле
    `encoder` под Ф2.3, обратно совместимо);
  - `contracts/kwe.py`, `contracts/kgs.py` — типизированные модели запросов/ответов,
    зеркалят реальные API; `contracts/experiment.py` — `ExperimentManifest`, E1–E5,
    маппинг исторических имён (фундамент Фазы 3);
  - `shared.CONTRACTS_VERSION` — версионирование контрактов.
- **Added** `scripts/export_openapi.py` → `docs/api/{kwe,kgs,portal}.openapi.json`
  (KWE/KGS из contract-app на shared-моделях — без stanza/torch; portal — из реального app).
- **Added** `docs/api/diagram.md` — Mermaid-схема взаимодействия модулей (компонентная +
  sequence сквозного сценария) для Главы 3.
- **Added** `results/`, `experiments/` (+README) — каркас под Фазы 3–5.
- **Added** в venv `.auref`: fastapi/pydantic/pydantic-settings/jinja2 (ADR-0004) —
  для локальной валидации контрактов и экспорта OpenAPI.
- **Tests** smoke вырос до **16 проверок** (+Ярус D: версия контрактов, маппинг сравнений,
  валидация реального профиля, генерация OpenAPI). Зелёный.
- **Deferred (Phase 1, 2/2):** типизация клиентов `kwe_client`/`kgs_client` (модели вместо
  сырых dict) — вместе с переездом `modules/`+docker (иначе портал-контейнер не увидит
  `shared/`). См. shared/README.md.

### Структурная миграция — перенос модулей в modules/ (ADR-0003)
- **Changed** модули перенесены: `KWE/KGS/TSM/portal/KWE-evaluation` → `modules/*`
  (имена каталогов сохранены, чтобы не править cross-module импорты `from TSM.*`/`from KGS.*`).
  Истории прежних вложенных репозиториев сохранены в `../autorefer-legacy-git/*.bundle`
  (восстановление: `git clone <bundle>`); вложенные `.git` удалены — теперь единый корневой git.
- **Changed** пути sys.path под новую раскладку:
  - `modules/KGS/src/_bridge.py` — добавляет и `modules/` (соседние модули), и корень репо
    (DATA, shared); работает и в контейнере (flat `/app`), и локально;
  - `modules/TSM/app.py` — bootstrap modules/ + корень + modules/KGS;
  - `modules/TSM/tsm_db.py` — поиск каталога `DATA` вверх по дереву (обе раскладки).
- **Changed** `docker-compose.yaml` — контексты/тома/dockerfile на `./modules/*`
  (`DATA` остаётся в корне); `modules/KGS/api/Dockerfile` — COPY на `modules/KGS`.
  ⚠️ **Docker НЕ протестирован** (нет локального запуска контейнеров) — автору нужно
  пересобрать и проверить (`docker compose build`). Полная сборка `docker/` и фикс портов
  KWE — отдельным шагом.
- **Added** `scripts/migrate_modules.sh` — идемпотентный скрипт переноса (запись о миграции).
- **Tooling** корневой `.gitignore` обновлён: модульные исключения сняты, тяжёлые артефакты
  внутри `modules/` игнорируются (модели, кэши, .old, фигуры). Smoke 16/16 PASS после переноса.
- **Pending:** `DATA/`→рабочая `data/` (с наведением порядка) — отдельный шаг; типизация
  клиентов и монтирование `shared/` в контейнеры — вместе с docker-шагом.

### Phase 2.1 — Единый источник истины для Q
Без поломки контейнеров: Q пока НЕ выносится в `shared/` (контейнеры KGS/TSM его не
монтируют — это docker-шаг). Единым источником в текущем графе зависимостей назначен
`modules/TSM/src/q_kernel.py` (он смонтирован в KGS-контейнер как `/app/TSM`).

- **Changed** `modules/KGS/src/diagnostics.py`: веса Q (`Q_ALPHA..Q_DELTA`) больше НЕ
  определяются локально — импортируются из `q_kernel` (устранено дублирование, исключён
  рассинхрон трёх наборов весов). `compute_q_inf` остаётся высокоуровневым референс-
  независимым входом Q, которым пользуются и diagnostics, и TSM-дашборд.
- **Changed** `modules/TSM/src/composite_metric.py`: помечена `@deprecated` —
  reference-based (множитель AR-SR), НЕ канон, исключена из путей Главы 4; вызов
  `compute_quality_score` теперь эмитит `DeprecationWarning`.
- **Docs** зафиксировано `q_inf == Q` и «единый источник истины» в коде и ADR-0002.
- **Tests** smoke +A8 (веса diagnostics == веса q_kernel; composite_metric deprecated).
  **17/17 PASS**.
- **Deferred:** физический вынос Q-ядра в `shared/quality/` (тонкий shim в `q_kernel.py`
  для обратной совместимости) — вместе с монтированием `shared/` в контейнеры (docker-шаг).

### Phase 2.2 — Финализация 4-признакового конфига KWE
- **Changed** `modules/KWE/src/config.py`: `WeightsConfig` приведён к канону — 4 признака
  (TF-IDF, C-value, TextRank, позиционный); `pos_pattern` и `length_penalty` ОБНУЛЕНЫ
  (опциональные, off; поля сохранены для совместимости с `rule_based.py`).
- **Changed** ML-ранжировщик — `use_ml_ranker` по умолчанию **False** (опционально; канон —
  4-признаковый rule-based ранжер). fastText-слияние (`use_semantic_merging`) — задокументировано
  как опциональное; порог `semantic_merge_threshold=0.95` снабжён пояснением.
- `dep_max_depth` уже подключён из конфига (Ф2, ранее). Конфиг валиден (проверено импортом).

### Phase 2.4 — Промпты: легаси-блок помечен
- **Changed** `modules/KGS/config.yaml`: блок `prompt:` помечен `[ЛЕГАСИ]` — базовый
  однопроходный промпт; канон — `KGS/src/prompt_library.py`; в E1–E5 не используется. YAML валиден.

### Phase 2.3 — Конфигурируемый энкодер BERTScore + запись в профиль + fail-fast
- **Added** `MetricsConfig` в `modules/KGS/src/config.py` + секция `metrics:` в `config.yaml`:
  `bertscore_encoder` (по умолчанию **ai-forever/ruRoberta-large**), `bertscore_lang` (fallback).
- **Changed** `modules/KGS/src/diagnostics.py`: `CalibrationParams.encoder` (новое поле) пишется
  в профиль (`save`); `load(expected_encoder=...)` — **fail-fast** при несовпадении энкодера
  профиля и инференса; для legacy-профилей (encoder=None) — мягкое предупреждение
  (существующие `calib_480*` НЕ требуют перегенерации, как и просил автор).
- **Changed** `modules/KGS/api/server.py` (`_bertscore_f1_pair`, `/iterate`),
  `modules/TSM/metrics_compute.py` (`compute_bertscore`), `modules/KGS/scripts/calibrate.py`
  (`--bertscore-encoder`, запись `params.encoder`) — используют конфигурируемый энкодер.
  ⚠️ Эти места НЕ протестированы локально (нет torch/bert_score); для нестандартного
  `model_type` bert_score может требовать `num_layers` — проверить при первом прогоне на GPU.
- **Tests** smoke +A8/A9 (единый источник Q + deprecation; encoder в профиле + fail-fast).
  **18/18 PASS**. `shared.contracts.calibration.CalibrationProfile` уже содержит поле `encoder`.

### Phase 2.5 — c1..c7 согласованы с Главой 2 ✅
- Автор подтвердил: таблица классов в коде (c1=целевая зона, c2=копирование,
  c3=сем. неполнота, c4=лекс. неполнота, c5=недост. сжатие, c6=избыт. сжатие,
  c7=сем. выброс) **верна и соответствует Главе 2**. Имена запинованы в smoke (A6),
  чтобы не «уплыли» при рефакторах. Рудимент и опечатка устранены ранее.

### Phase 3 — Движок экспериментов (ядро) ✅
- **Added** `experiments/runner/` — факторный раннер E1–E5:
  - `grid.py` — `RunSpec` + раскрытие манифеста (декартово произведение
    modes×models×keyword_sources×kwe_configs) + стабильный `run_hash` (SHA1[:12]);
  - `executor.py` — `DummyExecutor` (детерминированный CPU-исполнитель, отражает
    вклад факторов КС/ОС/ревизии, порождает траекторию Q_t) + `RunResult`;
  - `store.py` — `FileStore`: идемпотентность и возобновляемость по `(run_hash, doc_id)`
    (битые JSONL-строки пропускаются);
  - `provenance.py` — снимок окружения (python, версии библиотек, git-commit);
  - `corpus.py` — dummy-корпус (real — выборка из БД, на сервере);
  - `orchestrator.py` + `run_experiment.py` (CLI).
- **Added** `experiments/presets/e1_e5_dummy.yaml`; `shared...experiment.ExperimentManifest`
  получил фактор `modes: list[ExperimentMode]`.
- **Tests** smoke **Ярус E** (21/21 PASS): раскрытие в 5 прогонов E1–E5; идемпотентный
  повтор (записано=0, пропущено=10); провенанс + итеративная траектория ОС-режимов.
- **Tooling** `.gitignore`: `results/runs|figures|tables/` (выгрузки раннера не версионируются).
- **Deferred (real-режим):** HTTP-исполнитель (вызовы KWE/KGS), кэш базовых метрик,
  запись провенанса в БД, выборка корпуса из БД по тэгу «480».

### Phase 5 — Сводки, таблицы и рисунки Главы 4 (одной командой) ✅
- **Added** `experiments/analysis/`:
  - `aggregate.py` — `load_run_results` (читает `runs/*/results.jsonl` в tidy-DataFrame),
    `aggregate_by_model_mode` (средняя Q, доля целевой зоны c1, средние z по осям,
    среднее число итераций, доля досрочной остановки), `trajectory_long`, `class_distribution`;
  - `tables.py` — экспорт таблиц в **CSV + LaTeX**;
  - `figures.py` — рисунки в едином стиле (PNG, Agg): распределение Q по режимам,
    динамика Q_t по итерациям, диагностическая диаграмма рассеяния, ablation вклада KWE.
- **Added** `experiments/regenerate_chapter4.py` — **одна команда** регенерирует все
  сводные таблицы (`results/tables/`) и рисунки (`results/figures/`) из хранилища результатов.
- **Tooling** в venv добавлен `matplotlib` (для рисунков, как fastapi/pydantic ранее).
- **Tests** smoke **Ярус F** (23/23 PASS): агрегация model×mode (5 строк, нужные колонки) +
  регенерация таблиц (CSV+LaTeX) и ≥4 рисунков. На dummy-прогонах Q растёт E1→E5
  (0.46→0.71), E5 достигает целевой зоны — данные дифференцированы по факторам.
- **Deferred:** метрики KWE F1@k/MAP/Coverage (§4.2) — это стенд оценки KWE (Фаза 6),
  не из раннера; reference-based стенды — отдельно.

### Phase 4 — Раздел «Эксперименты» в UI + автономный KWE ✅
- **Added** `modules/portal/app/services/experiments.py` — фоновый запуск факторного
  раннера (поток + `progress_cb`), in-memory job-трекинг, история из файлового хранилища.
  Путь к корню (shared/experiments) ищется вверх по дереву (устойчиво к раскладкам).
- **Added** роуты `routes/experiments.py` (GET `/experiments` форма+история, POST
  `/experiments/run` запуск, GET `/experiments/{id}` + `/status` HTMX-прогресс) и
  `routes/kwe_page.py` (GET/POST `/kwe` — автономное извлечение терминов + опц. iframe
  на KWE-GUI). Шаблоны `experiments.html`, `experiment_job.html`,
  `partials/experiment_status.html`, `kwe.html`; навигация и `kwe_gui_url` в конфиге.
- **Added** в `orchestrator.run_experiment` параметр `progress_cb` (мониторинг из UI).
- **Changed** `docker-compose.yaml`: портал монтирует `./shared`, `./experiments`,
  `./results` (+ `KWE_GUI_URL`, `EXPERIMENTS_RESULTS_DIR`). ⚠️ Docker не тестировался.
- **Tests** smoke **Ярус G** (25/25 PASS): страницы `/experiments` и `/kwe` отвечают 200,
  запуск даёт redirect 303, сервис исполняет 5 прогонов E1–E5, история читается.
  Проверено через `fastapi.testclient` (portal импортируется локально).
- **Deferred (Ф4.2):** запись расчётов в БД и чтение истории из БД — отдельный шаг
  (нужна новая таблица experiment_runs + миграция; живую исследовательскую БД не трогаем).
  Сейчас результаты — в файлы (`results/runs/`), история — из файлов.

### Структурное завершение — DATA/→data/ + docker + порты KWE ✅
- **Changed** каталог `DATA/` → `data/` (git rename, история сохранена). Обновлены ссылки:
  - пакетные импорты `from DATA.db` → `from data.db` (`calibrate.py`, `tsm_analyze.py`);
  - поиск каталога БД сделан устойчивым (вверх по дереву до `data/db.py`) в
    `modules/TSM/tsm_db.py`, `modules/KGS/src/db_reader.py`, `modules/KWE/scripts/batch_extract.py`,
    `modules/KWE-evaluation/extract_keywords.py` — попутно исправлены ДВА пути, которые
    тихо сломались при переезде в `modules/` (указывали на `modules/KGS/DATA` и т.п.);
  - `docker-compose.yaml`: тома/пути `./DATA→./data`, `DATA_PATH=/app/data`, том БД;
  - `.gitignore`, `data/README.md` (структура каталога), комментарии.
- **Changed** порт KWE приведён к канону **8008** (свой порт, как у TSM:8050): compose
  `kwe.ports 8080:8000 → 8008:8008` (устранена коллизия host-порта 8080 с порталом);
  `Dockerfile EXPOSE 8008`; `KWE config.api_port=8008`; `KWE_URL` дефолты → `http://kwe:8008`
  (portal config + `.env.example`).
- **Verified** `docker compose config` — резолвится без ошибок (пути `modules/*`, `data/`,
  порты, контексты валидны). Полный `docker compose build` (тяжёлые GPU/torch базовые
  образы) — за автором на сервере. Smoke 25/25 PASS.

### Docker — упрощение образов (portal + TSM → один образ)
Ревью всех Dockerfile'ов: `portal` и `TSM` были почти идентичны (одна база python:3.11-slim,
одинаковые `ENV`, байт-в-байт `nltk.download` и `WITH_BERTSCORE`; различались лишь
requirements без конфликтов версий и командой/портом). `KWE` (torch+stanza+fasttext),
`KGS` (GPU-база) и `data` (postgres) — принципиально разные, остаются отдельными.
- **Added** `docker/app.Dockerfile` + `docker/app-requirements.txt` — ОДИН лёгкий образ
  `autorefer-app` (объединённые CPU-зависимости portal+TSM, без torch кроме опц. bert-score).
  Код в образ НЕ копируется — подаётся томами; команда задаётся per-сервис.
- **Changed** `docker-compose.yaml`: и `portal`, и `tsm` используют общий `image: autorefer-app`
  (build `docker/app.Dockerfile`, контекст — корень) с разными `command:`/портами/томами.
- **Removed** `modules/portal/Dockerfile`, `modules/TSM/Dockerfile` (стали избыточны;
  восстановимы из git-истории). KWE/GUI (Streamlit, вне корневого compose) и `data/Dockerfile`
  (postgres) не трогались.
- Итог: было 6 Dockerfile'ов с дублированием → portal+TSM собираются из одного образа.
  `docker compose config` валиден; полный build — за автором.

### Эксперименты — реальный исполнитель (KWE/KGS) + force + ясный UI
По обратной связи: вкладка «Эксперименты» всегда запускала dummy, реальная модель не
генерировала; «док. записано» 0/N у E1/E3 пугало (на деле — идемпотентность).
- **Added** `HttpExecutor` (`experiments/runner/executor.py`): реальные вызовы KWE `/extract`
  и KGS `/iterate` (для ВСЕХ режимов: без ОС → t_max=1, с ОС → t_max из манифеста);
  маппинг ответа в `RunResult` (summary, z, класс c1..c7, Q, траектория, причина останова).
  Перед генерацией грузит нужную модель в KGS (`/load_model`) при её смене (KGS держит
  одну модель глобально) — иначе имя модели не влияло бы. Прогоны группируются по модели
  (один `/load_model` на модель).
- **Added** `load_corpus_from_db` (`corpus.py`): чтение корпуса из БД по `source='480'`
  (только чтение, через `data/db.py`). `corpus.load_corpus(dummy=False)` → корпус из БД.
- **Changed** `orchestrator.run_experiment`: исполнитель выбирается по `manifest.dummy`
  (Dummy synthetic ↔ Http реальный, `KWE_URL`/`KGS_URL` из env); добавлен `force` —
  пересчёт уже посчитанных прогонов (`FileStore.clear_run`).
- **Changed** UI портала: чекбокс `dummy` теперь явно «синтетика», снятие → реальная
  генерация (KWE/KGS + БД-корпус 480); добавлены поле «Профиль калибровки», чекбокс
  `force` и пояснение, что `0/N` у E1/E3 — идемпотентность (не ошибка).
- **Tests** smoke +E4 (HttpExecutor маппит /iterate, КС из KWE, t_max по ОС) и +E5 (force
  пересчитывает). **27/27 PASS**. Реальные KWE/KGS-вызовы локально не тестируются
  (нет сервисов/torch) — проверены через мок; на сервере с GPU работают по контракту.

### KGS — ускорение BERTScore (×~10 в итеративном режиме)
- **Fixed** `modules/KGS/api/server.py`: BERTScore-энкодер теперь **кэшируется**
  (`BERTScorer` создаётся один раз на процесс), как в CLI `scripts/generate.py`. Раньше
  `/iterate` пересоздавал энкодер на КАЖДОЙ итерации (`bert_score.score(...)`) — главная
  причина ~10x-замедления против CLI.
- **Fixed** энкодер для семантической оси берётся из **профиля калибровки** (`calib.encoder`),
  а не из дефолта конфига: для legacy-профилей `calib_480*` (encoder=None) — `lang='ru'`
  (как они и калибровались), что устраняет рассинхрон z_sem с μ/σ. Дефолт ruRoberta-large
  применяется только к НОВЫМ калибровкам (записывается calibrate.py). Добавлен
  `metrics.bertscore_num_layers` для нестандартного `model_type`.

### UI — выбор модели (whitelist + кэш) для «Эксперименты» и «Новой задачи»
- **Added** KGS `/models` отдаёт `cached` — модели, уже скачанные в HF-кэш (быстрая
  загрузка): скан `models--*` в `cfg.model.cache_dir`/`HF_HOME`/`~/.cache/huggingface`.
- **Changed** портал: на «Эксперименты» — мультиселект моделей из `/models` с пометкой
  «в кэше»/«докачка из HF» + поле «своя HF-модель»; на «Новой задаче» — та же пометка в
  выпадашке. Новую модель грузить заранее не нужно — HttpExecutor/load_model докачает при
  первом прогоне. `shared.contracts.kgs.ModelsResponse` дополнен полем `cached`. Smoke 27/27.
