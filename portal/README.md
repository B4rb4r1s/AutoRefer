# Portal — оркестратор и главное приложение AutoRefer

Единственный оркестратор сквозного сценария и операторский интерфейс:
**текст → KWE (термины) → KGS (реферат; KGS внутри зовёт TSM за диагнозом) →
сохранение в БД**. Плюс эксперименты над выборкой корпуса, управление
калибровкой TSM и индикаторы доступности сервисов.

Принцип: **чем проще, тем лучше** — синхронные HTTP-клиенты, фоновые задачи
без брокеров, состояние прогонов в БД.

**Границы (бриф §1):** portal не считает метрики (это TSM), не грузит модели
(проксирует выбор в KGS), не калибрует сам (зовёт TSM `/calibrate`); термины
извлекает portal (зовёт KWE) и передаёт их в KGS готовым списком.

> **Статус: Ф0–Ф6 — все фазы брифа выполнены.** Консоль запуска (`/`) со всеми
> настройками §4, эксперименты (`/experiments`) с CSV, **исследования**
> (`/studies`) — факторный перебор конфигураций Главы 4 (§9) с идемпотентным/
> возобновляемым раннером и сводками модель×режим (CSV/Markdown/LaTeX),
> калибровка (`/calibration`) и история (`/history`) — всё в фоне со статусом
> в БД. Индикаторы доступности **гейтят операции** (§7). Portal оркеструет
> готовые сервисы, не считает метрики и не грузит модели. См. `CHANGELOG.md`.

## Структура

```
src/
  config.py       # адреса сервисов, DB_DSN (строго), таймауты   (реализовано)
  schemas.py      # контракт API: RunConfig/RunRequest/…         (реализовано)
  clients/        # kwe, kgs, tsm: Http + Dummy + фабрики        (реализовано)
  db.py           # data/db.py (вверх по дереву) + слой portal_runs (реализовано)
  health.py       # пинг /health сервисов и БД                   (реализовано)
  api.py          # FastAPI: прогоны, индикаторы, история, прокси (реализовано)
  orchestrator.py # сквозной сценарий одного документа           (реализовано, Ф1)
  tasks.py        # фоновое исполнение, статусы в БД             (реализовано, Ф1)
  experiments.py  # пакетный запуск конфигурации над выборкой    (реализовано, Ф3)
  results.py      # CSV-выгрузка результатов эксперимента        (реализовано, Ф3)
  calibration.py  # запуск калибровки через TSM (§6)             (реализовано, Ф4)
  study.py        # факторный перебор Главы 4 (§9): сетка+раннер (реализовано, Ф6)
web/              # операторский интерфейс (vanilla JS, без сборки):
                  #   index.html + run.js — консоль запуска (§4)
                  #   experiments.html + experiments.js — эксперименты (§5)
                  #   studies.html + studies.js — факторный перебор (§9)
                  #   calibration.html + calibration.js — калибровка (§6)
                  #   history.html + history.js — история из БД
                  #   common.js — индикаторы, палитра c1…c7, рендер результата
                  #   styles.css — светлая/тёмная тема
tests/            # контракты, клиенты (MockTransport), live-БД (skip без PG)
scripts/export_openapi.py   # выгрузка openapi.json в docs/api/
results/          # CSV-выгрузки экспериментов (runtime, вне VCS)
```

## Контракт API

| Метод | Путь | Назначение |
|------|------|-----------|
| GET  | `/health` | живость портала (быстрая) |
| GET  | `/api/services` | индикаторы KWE/KGS/TSM/БД (§7) |
| GET  | `/api/publications` | лёгкий список публикаций (подвыборка §8) |
| POST | `/api/runs` | одиночный прогон сквозного сценария (Ф1) |
| GET  | `/api/runs` · `/api/runs/{id}` | история и состояние прогонов (из БД) |
| POST | `/api/runs/{id}/cancel` | мягкая отмена (Ф1) |
| POST | `/api/experiments` | пакетный прогон конфигурации над выборкой, в фоне |
| GET  | `/api/experiments/{id}` | эксперимент + его элементы по документам |
| GET  | `/api/experiments/{id}/export.csv` | CSV-выгрузка результатов (§8) |
| POST | `/api/studies` | факторный перебор конфигураций над выборкой (§9), в фоне |
| GET  | `/api/studies/{id}` | исследование, конфигурации, сводка модель×режим |
| GET  | `/api/studies/{id}/export.csv` · POST `…/resume` | сводная CSV · возобновление |
| POST | `/api/calibrations` | калибровка профиля через TSM `/calibrate`, в фоне |
| GET  | `/api/kwe/methods` | методы извлечения KWE (прокси) |
| GET  | `/api/kgs/models` · POST `/api/kgs/load_model` | модели KGS (прокси) |
| GET  | `/api/kgs/registries` | реестры ι/f KGS (прокси) |
| GET  | `/api/kgs/deps` | бэкенды генерации KGS и доступность соседей (прокси) |
| GET  | `/api/profiles[/{id}]` | профили TSM (прокси); пополняется калибровкой |
| GET  | `/` · `/experiments` · `/studies` · `/calibration` · `/history` | операторский интерфейс |

Swagger — `/docs`; экспорт схемы — `python scripts/export_openapi.py` →
`docs/api/portal.openapi.json`.

**Конфигурация прогона** (`RunConfig`, §4): три бинарных параметра режима с
именами KGS (`use_keywords` / `use_feedback` / `revise`; `use_feedback=false` —
однопроходная генерация), модель+бэкенд, θ0 (зеркало KGS Theta, всё
опционально), `t_max`, источник терминов (`terms.method/top_k/params` — методы
из KWE `/methods`), `profile_id` TSM. Пресеты E1–E5 выставляют флаги в UI;
поле `preset` — метка провенанса, флаги не меняет.

**Состояние прогонов** — таблица `portal_runs` (миграция
`data/migrations/2026_07_portal_runs.sql`, применяется на старте идемпотентно):
одиночные прогоны, эксперименты (элементы через `parent_id`), калибровки;
полная конфигурация в `config` (провенанс §9), итог в `result`, прогресс —
в `progress`. Повисшие после перезапуска задачи помечаются `interrupted`.

## Запуск

**Локально (WSL, venv `.auref`, из корня репозитория):**
```bash
DB_DSN=postgresql://user:1234@localhost:5535/articles \
  .auref/bin/python -m uvicorn src.api:app --port 8080 --app-dir portal
```
Без `DB_DSN` портал поднимется, но операции с БД будут отвечать 503
(строгий режим — решение Gate: авторежима data/db.py с уходом в живую
удалённую БД у портала нет).

Локальный postgres с копией серверной БД: `docker compose up tsm-db` в
`modules/TSM` (порт **5535**, том `data/articles_pgdata`) либо
`data/docker-compose.yaml` (порт 5534).

**Проверка UX без сервисов (клиенты-заглушки):**
```bash
PORTAL_KWE_DUMMY=true PORTAL_KGS_DUMMY=true PORTAL_TSM_DUMMY=true \
  .auref/bin/python -m uvicorn src.api:app --port 8080 --app-dir portal
```

**Docker (сборка из корня репозитория):**
```bash
docker build -f portal/Dockerfile -t autorefer-portal .
docker run --rm -p 8080:8080 -e KWE_URL=http://kwe:8008 \
  -e KGS_URL=http://kgs:8010 -e TSM_URL=http://tsm:8020 \
  -e DB_DSN=postgresql://… autorefer-portal
```

## Переменные окружения

| Переменная | Дефолт | Смысл |
|---|---|---|
| `KWE_URL` / `KGS_URL` / `TSM_URL` | `http://localhost:8008/8010/8020` | адреса сервисов (каноны портов) |
| `DB_DSN` | — | общая БД, СТРОГО (нет → 503 и красный индикатор) |
| `PORTAL_PORT` | 8080 | порт портала |
| `PORTAL_KWE_TIMEOUT_S` | 600 | таймаут KWE (первая инициализация Stanza долгая) |
| `PORTAL_KGS_TIMEOUT_S` | 3600 | таймаут KGS (итерационный цикл) |
| `PORTAL_TSM_TIMEOUT_S` | 7200 | таймаут TSM (калибровка по корпусу) |
| `PORTAL_HEALTH_TIMEOUT_S` | 2 | таймаут health-пинга |
| `PORTAL_KWE_DUMMY` и т.п. | false | клиенты-заглушки портала (не путать с KGS_DUMMY самих сервисов) |
| `PORTAL_DEFAULT_SOURCE` | 480 | целевой корпус по умолчанию (§8) |

## Тесты

```bash
# Контракты API, клиенты, оркестратор на фейках (сервисы и БД не нужны):
.auref/bin/python portal/tests/test_contracts.py
.auref/bin/python portal/tests/test_clients.py
.auref/bin/python portal/tests/test_orchestrator.py
.auref/bin/python portal/tests/test_experiments.py
.auref/bin/python portal/tests/test_calibration.py
.auref/bin/python portal/tests/test_study.py
# Слой прогонов и живой e2e (прогон/эксперимент/калибровка/исследование; PG, иначе SKIP):
.auref/bin/python portal/tests/test_db_runs.py
.auref/bin/python portal/tests/test_e2e_run.py
# или всё разом:
.auref/bin/python -m pytest portal/tests -q
```

## Результаты на диске

```
results/
  experiments/experiment_<id>.csv     одиночные эксперименты (из консоли)
  study_<id>/                         исследование (факторный перебор §9)
    summary.csv|md|tex|json           агрегаты бэкенд×модель×режим
    items.csv                         все документы всех конфигураций (long format)
    configs.csv                       манифест: конфигурация → файл эксперимента
    provenance.json                   полная запись прогона (см. ниже)
    experiments/experiment_<id>.csv   детализация по конфигурации
```

- **`items.csv`** — главная таблица для анализа: строка = (конфигурация ×
  документ), колонки конфигурации рядом с результатом. Любая группировка —
  одной строкой в pandas, без склейки файлов.
- **`provenance.json`** делает каталог самодостаточным: дизайн и база
  конфигурации, выборка и **точные id документов** (фильтр `source/tag` со
  временем даст другой набор), версия портала и снимок доступности сервисов на
  момент запуска, статусы и тайминги, полная `RunConfig` каждой конфигурации с
  сигнатурой и агрегатами, карта файлов. Прогон восстанавливается по одному
  файлу, без обращения к БД.

Все файлы — производные от БД: если расчёт прервался и они не записались,
достаточно кнопки **«Записать таблицы»** (`POST /api/studies/{id}/tables`) —
пересчёт не нужен. Провенанс доступен и как загрузка:
`GET /api/studies/{id}/provenance.json`.

Рисунки Главы 4 (§9) строятся не в портале: визуализацией диагностических
распределений владеет дашборд TSM. Portal отдаёт машиночитаемые сводки, из
которых рисунки регенерируются в дашборде/ноутбуке.

## Фазы (бриф §11)

Ф0 каркас+клиенты ✓ → Ф1 сквозной сценарий + фон ✓ → Ф2 операторский
интерфейс (§4) ✓ → Ф3 пакетные эксперименты + CSV (§5) ✓ → Ф4 калибровка
(§6) ✓ → Ф5 индикаторы и гейтинг операций (§7) ✓ → Ф6 задел движка
экспериментов Главы 4 (§9) ✓ — **все фазы брифа выполнены.**

Доработки после приёмки: устойчивость расчётов к сбоям и обрывам БД, раскладка
результатов по каталогам исследований, страница **«Данные»** (`/data`) — обзор
БД, выгрузка и уборка прогонов, браузер корпуса.
