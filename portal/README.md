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

> **Статус: Ф0–Ф2 (операторский интерфейс).** Полноценная консоль запуска
> (`/`): выбор источника (новый текст | публикация из корпуса), три флага
> режима + пресеты E1–E5, модель/бэкенд, θ0 (ι/f из реестров + свои тексты,
> k/τ/s/T_max), источник терминов с параметрами метода, профиль TSM; живой
> прогресс по шагам, результат (реферат, класс, Q, z, тайминги, термины,
> траектория) и отмена. Страница истории (`/history`) из БД с деталями
> прогона. `POST /api/runs` исполняет сценарий в фоне. `/api/experiments`
> → 501 до Ф3, `/api/calibrations` → до Ф4. См. корневой `CHANGELOG.md`.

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
  experiments.py  # пакетный запуск конфигурации над выборкой    (Ф3)
  results.py      # CSV-выгрузки, таблицы Markdown/LaTeX         (Ф3)
web/              # операторский интерфейс (vanilla JS, без сборки):
                  #   index.html + run.js — консоль запуска (§4)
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
| POST | `/api/experiments` | конфигурация × выборка, в фоне (Ф3) |
| POST | `/api/calibrations` | калибровка через TSM `/calibrate` (Ф4) |
| GET  | `/api/kwe/methods` | методы извлечения KWE (прокси) |
| GET  | `/api/kgs/models` · POST `/api/kgs/load_model` | модели KGS (прокси) |
| GET  | `/api/kgs/registries` | реестры ι/f KGS (прокси) |
| GET  | `/api/profiles[/{id}]` | профили TSM (прокси) |
| GET  | `/` · `/history` | операторский интерфейс: консоль запуска и история |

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
# Слой прогонов и живой e2e-прогон (нужен локальный postgres; без него — SKIP):
.auref/bin/python portal/tests/test_db_runs.py
.auref/bin/python portal/tests/test_e2e_run.py
# или всё разом:
.auref/bin/python -m pytest portal/tests -q
```

## Фазы (бриф §11)

Ф0 каркас+клиенты ✓ → Ф1 сквозной сценарий + фон ✓ → Ф2 операторский
интерфейс (§4) ✓ **(сейчас)** → Ф3 пакетные эксперименты + CSV (§5) →
Ф4 калибровка (§6) → Ф5 индикаторы во всех страницах (§7) →
Ф6 задел движка экспериментов Главы 4 (§9).
