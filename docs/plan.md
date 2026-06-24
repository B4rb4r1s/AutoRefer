# AutoRefer — Фаза 0: инвентаризация, фиксация поведения, план

Документ Фазы 0 (см. бриф «доработка под экспериментальную часть, Глава 4»).
Статус: **подготовлен, ожидает согласования (Gate)**. Структурные изменения
(перенос каталогов, контейнеры, схема БД) НЕ выполнялись.

Дата: 2026-06-24.

---

## 1. Инвентаризация проекта

### 1.1 Модули и точки входа

| Модуль | Назначение | Точка входа | Сервис/порт | Веб-фреймворк |
|---|---|---|---|---|
| **KWE** | извлечение ключевых терминов | `KWE/src/app.py` (`app`), CLI `KWE/src/cli.py`, `__main__.py` | uvicorn (порт несогласован, см. §4.5) | FastAPI |
| **KGS** | итеративное реферирование + диагностика (TSM-ядро) | `KGS/api/server.py` (`app`) | `kgs:8010` | FastAPI |
| **TSM** | дашборд визуализации диагностики | `TSM/app.py` (Dash) | `tsm:8050` | Dash/Flask |
| **portal** | оркестратор KWE→KGS→диагностика, оператор, история, калибровка | `portal/app/main.py` (`app`) | `portal:8080` | FastAPI + Jinja2/HTMX |
| **DATA** | слой БД, загрузчики корпуса, схема | `DATA/db.py` (`Database`), `DATA/schema.sql` | PostgreSQL | psycopg3 |
| **DepTrees** | визуализация деревьев зависимостей (вспом.) | `DepTrees/app.py` | — | — |
| **KWE-evaluation** | стенд оценки KWE (§4.2) | `KWE-evaluation/runner.py`, `run.sh` | — | — |

Дополнительно: `.auref/` — рабочий venv (Python 3.10, частичный набор зависимостей).

### 1.2 Конфигурации

- `KGS/config.yaml` — модель, БД, ключевые слова, **`prompt:` (легаси-промпт)**, параметры генерации.
  ⚠️ В брифе он назван `config-KGS.yaml`; фактическое имя — `KGS/config.yaml`.
- `KWE/src/config.py` — `ExtractionConfig` (pydantic), веса признаков, опции парсинга.
- `portal/app/config.py` — `Settings` из ENV (URL сервисов, DSN, `KGS_DUMMY`/`KWE_DUMMY`, таймауты).
- `TSM/tsm_config.py` — конфиг дашборда.
- `.env.example`, `docker-compose.yaml` (корень), а также модульные `KWE/docker-compose.yml`, `DATA/docker-compose.yaml`.

### 1.3 Каталоги данных и артефактов

- `DATA/` — `articles.sql`, `schema.sql`, `articles_pgdata/` (bind-mount тома PG), загрузчики `load_*.py`, `cyberleninka.db`.
- `KGS/calibration/` — 12 профилей `calib_480*.json` (+ `_ci`, `_folds`).
- `KGS/results/`, `KGS/results_0/` — исторические прогоны (`metrics_e2*`, `pilot_E*`, `smoke_E*`).
- `KGS/notebooks/figures/`, `TSM/TSM-figures/`, `TSM/.old/` — рисунки/таблицы для глав.
- `KWE/MODELS/` — `cc.ru.300.bin` (fastText), `corpus_stats.*`, `ml_ranker_test.pkl`, stanza-модели.
- `KGS/.hf_cache/` — кэш HF (Qwen2.5-7B, mBERT, mT5).
- `KWE-evaluation/reports/` — отчёты стенда KWE.

### 1.4 Утилитарные скрипты (сейчас в корнях модулей — кандидаты в `scripts/`)

- KGS: `scripts/{calibrate,evaluate,generate,infer,tsm_analyze}.py`, `runners/**` (десятки `.sh`), `tmp/**`.
- KWE: `scripts/{batch_extract,build_corpus_stats,train_ml_ranker,download_*}.py`.
- DATA: `load_*.py`, `clean_texts.py`, `preprocessing.py`, `*.sql`.
- TSM: `scripts/*.ipynb`, `src/visual/*`.

### 1.5 Зависимости (по модулям)

`requirements.txt` есть в: `KGS/api/`, `KGS/`, `KWE/`, `KWE/GUI/`, `TSM/`, `portal/`, `KWE-evaluation/` (через `run.sh`).
Тяжёлые: `torch`, `transformers`, `flash-attn`, `bert-score`, `stanza`, `dash`, `fasttext`.

**Фактически установлено в `.auref` (CPU, частично):**
есть `httpx, numpy, pandas, transformers, pymorphy3, scipy, psycopg(3), pyyaml`;
**нет** `fastapi, pydantic, torch, pytest, bert_score, rouge_score, stanza, sklearn, fasttext, dash, psycopg2`.
Следствие: smoke-тест и юнит-тесты Фаз 0–2 проектируются на «голом» ядре (numpy+pymorphy3),
без web-фреймворков и GPU. Полные прогоны — за автором.

### 1.6 Оркестрация (Docker Compose, корневой)

Профили: `default` (portal+kwe), `kgs`, `tsm`, `db`. Smoke без LLM: `KGS_DUMMY=1 docker compose up portal kwe`.
GPU-резервирование (`nvidia`) прописано во всех сервисах. Dockerfile-ы: `KWE/Dockerfile`,
`KGS/api/Dockerfile`, `TSM/Dockerfile`, `portal/Dockerfile`, `DATA/Dockerfile`.

---

## 2. Фиксация текущего поведения (smoke-тест)

Добавлено (аддитивно, без изменения существующего кода):

- `tests/smoke/smoke_core.py` — страховочная сетка из 11 проверок, 3 яруса;
- `tests/smoke/run_smoke.sh` — запуск на `.auref` или системном python.

Запуск: `bash tests/smoke/run_smoke.sh` → **PASS=11, FAIL=0, SKIP=0**.

Что зафиксировано:

- **Ярус A (ядро Q + диагностика, KGS/src/diagnostics.py):** равные веса 0.25×4 (сумма=1);
  `Q(0,0,0)=1` (sym и asym); референс-независимость (в сигнатурах `compute_q_inf`/`diagnose`
  нет авторского реферата); реальный профиль `calib_480_q.json` грузится (fail-fast пройден),
  диагностика «в среднем» → класс **c1**, Q=1; каноническое отображение **c1..c7**; таблицы
  `CLASS_NAMES`/`CLASS_CODES` покрывают 1..7.
- **Ярус B (dummy-контракт KWE→KGS):** KWE отдаёт термины; `/summarize` — реферат+мета;
  `/iterate` — реферат + `best_q_inf` + класс∈1..7 + `stop_reason` + траектория.
- **Ярус C (персистентность, portal/pipeline.py):** запись метрик идёт с
  `comparison_type='text_vs_machine'`; имена уплощаются (`rouge1_f`, `rougeL_f`, `bleu`,
  `chrf`, `meteor`, `compression_ratio`). Проверка через in-memory подмену БД —
  **без сайд-эффектов на реальную исследовательскую БД** (она доступна, см. §4.6).

Этот тест — обязательный «зелёный» инвариант перед/после каждого рефактора Фаз 1–6.

---

## 3. Рассогласования «код ↔ диссертация» (перечень, БЕЗ исправлений)

### 3.1 Три набора весов Q  (канон — 0.25×4)
- `TSM/src/q_kernel.py:114-117` — модульные дефолты **0.35/0.30/0.10/0.25**.
  В активном пути НЕ используются: `diagnostics.py` передаёт веса явно.
- `KGS/src/diagnostics.py:1009-1012` — **0.25×4** (канон, активный путь). ✓
- `TSM/src/composite_metric.py:18-26` — **0.45/0.25/0.15/0.15**, причём это
  **референс-зависимая** метрика (множители `semantic_as`/`lexical_as` из `AR-SR`/`OT-AR`) — легаси.

  → Задача Ф2.1: единый источник истины для Q; дефолты `q_kernel.py` привести к 0.25×4
  (или убрать дефолты, заставив передавать веса); `composite_metric.py` → `@deprecated`/`legacy/`.

### 3.2 Две системы промптов
- `KGS/src/prompt_library.py` — канон (инструкции `INSTR_*`, диагностически-управляемые θ).
- `KGS/config.yaml` блок `prompt:` — легаси (однопроходный базовый промпт). Используется в `/summarize`.
  → Задача Ф2.4: пометить легаси, не использовать в E1–E5.

### 3.3 Жёсткая глубина обхода в KWE
- `KWE/src/candidates/generator.py:149` — `collect_dependents(..., max_depth=2)` зашито,
  при этом `KWE/src/config.py:35` имеет `dep_max_depth` (default=**6**). Конфиг игнорируется.
  → Задача Ф2.2: подключить `self.config.dep_max_depth`.

### 3.4 Дубли типов сравнений и схемы калибровки
- Две параллельные номенклатуры сравнений:
  - БД/канон (`DATA/schema.sql:101`, CHECK): `text_vs_author | text_vs_machine | author_vs_machine`;
  - TSM-датафреймы (`tsm_engine.py`, `tsm.py`, `app.py`, `composite_metric.py`): `OT-AR | OT-SR | AR-SR`.
  Маппинг между ними — только в `TSM/tsm_db.py:227-232`. Дублируется смысл, легко рассинхронить.
- Схема калибровочного профиля описана в `diagnostics.CalibrationParams` и частично повторяется в
  сводках API (`KGS/api/server.py:_calibration_summary`) и заглушке клиента.
  → Задача Ф2/«shared»: единый `shared/`-контракт типов сравнений и профиля калибровки.

### 3.5 Дополнительно найдено (вне списка брифа)
- **KWE: 6 весов признаков**, а не 4. `WeightsConfig`: `tfidf/c_value/textrank/position` (канон)
  **+ `pos_pattern=0.05` + `length_penalty=0.05`** — лишние. → Ф2.2 (обнулить/вынести опционально).
- **Мёртвый/баговый код классификации** в `diagnostics.py`:
  - `classify()` (legacy `tau_zscore`): список `violations` никогда не наполняется → ветки
    `len(violations)>=2`/`==0` недостижимы (строки ~813-819); ранние `return` работают корректно.
  - `classify_kernel()`: то же; строка ~1000 `return violations[:-1]` вернула бы **list**, не int
    (латентный баг, недостижим). + рудиментарный смысл «≥2 нарушений → c7» в docstring.
    → Ф2.5 (чистка, согласование c1..c7, удаление рудиментов).
- **Энкодер BERTScore не фиксируется в профиле**: в `calib_480_q.json` нет поля `encoder`.
  → Ф2.3 (конфигурируемый энкодер по умолчанию `ai-forever/ruRoberta-large`, запись имени в
  профиль + fail-fast при несоответствии — расширить существующую проверку конвенции в `load()`).
- `CalibrationParams.classification_mode` default=`"kernel"`, но рабочие профили `*_q.json` —
  `"tau_zscore"`. Не баг, но источник путаницы; задокументировать канон Главы 2.

---

## 4. Карта данных и интеграции (для понимания контрактов Фазы 1)

### 4.1 Поток
`portal.pipeline.run_task`: clean(опц.) → `add_publication` → **KWE `/extract`** →
`add_extracted_keywords` → **KGS `/summarize`|`/iterate`** → `add_machine_abstract` →
**TSM-метрики** (`portal/tsm_metrics.py` → `TSM/metrics_compute.py`) → `add_metric(text_vs_machine)`.

### 4.2 Контракты (фактические, для Ф1)
- KWE: `POST /extract {text, config_overrides{top_k,...}}` → `{doc_id, keywords[{normalized_surface_form,score,features,origin}], processing_meta}`; `GET /health`; `POST /bulk`; `GET /config`.
- KGS: `GET /health|/models`; `POST /load_model`; `POST /summarize`; `POST /iterate`
  (→ `best_summary, best_q_inf, final_diagnostic_class, final_class_code, final_z, trajectory[...], stop_reason`);
  `GET|PUT /prompts`; `GET /calibrations[/{name}]`; `POST /calibrations/start`; `GET /calibrations/jobs/{id}`.
- portal: роуты `home, tasks, history, calibration`; `GET /api/health`.
- TSM: Dash-приложение (callbacks), без явного REST.

### 4.3 Режимы E1–E5 (исторические имена в результатах)
В `KGS/results/`: `metrics_e2*`, `metrics_e24*`, `metrics_e3*`, `metrics_e4*`, `e4-rev_safe*`,
`pilot_E2/E3/E4/E2-4`, `smoke_E*`. Раннеры — `KGS/runners/by_keywords`, `by_models`, `stage0/*`.
Нужен формальный маппинг E1..E5 ↔ эти имена (Ф3.2).

### 4.4 Классы диагностики (факт в коде, `diagnostics.py:757-777`)
c1=целевая зона, c2=копирование, c3=сем. неполнота, c4=лекс. неполнота,
c5=недост. сжатие (длинно), c6=избыт. сжатие (коротко), c7=сем. выброс.
⚠️ В `CLASS_NAMES` опечатка `"исбыт."`→`"избыт."`; формулировки c5/c6 сверить с таблицей Главы 2.

### 4.5 Несоответствия портов KWE (инфраструктура)
- `docker-compose.yaml`: `kwe.ports "8080:8000"`, но `command` поднимает uvicorn на `--port 8008`,
  healthcheck бьёт `:8008`. Контейнерный порт по факту 8008, а маппинг указывает 8000.
- **Коллизия host-порта 8080**: и `kwe` (`8080:8000`), и `portal` (`8080:8080`) в дефолтном профиле.
- `config.py.api_port=8000`, `.env.example KWE_URL=http://kwe:8000`, а portal-ENV `KWE_URL=http://kwe:8008`.
  → согласовать единый порт KWE (Gate, инфраструктура; вероятный канон — 8008, отдельный публичный порт по аналогии с TSM:8050 — это и есть задача Ф4.3).

### 4.6 Доступность БД
Удалённая исследовательская БД `10.36.60.78:5533` — **доступна** (порт открыт). Локальные
(`127.0.0.1:5534`, `localhost:5432`) — закрыты. Поэтому автотесты НЕ пишут в БД по умолчанию;
для live-проверки персистентности предусмотреть отдельный, явно включаемый флагом прогон.

---

## 5. Предлагаемая целевая структура (Gate — НЕ выполнять без согласования)

Совпадает с брифом, миграцией (а не пересозданием), с сохранением импортов:

```
repo/
  shared/      # типы сравнений (text_vs_* ↔ OT/AR/SR), профиль калибровки, манифест эксперимента, контракты API
  modules/{kwe,kgs,tsm,portal}/
  experiments/ # манифесты, пресеты E1–E5, факторный раннер
  results/     # csv/parquet/json, figures/, tables/
  data/        # корпуса, калибровки, словари (крупное — в .gitignore)
  scripts/     # утилиты из корней модулей
  docs/        # plan.md, decisions.md (ADR), api/ (openapi+диаграмма), changelog
  docker/      # Dockerfile-*, docker-compose.yaml
  tests/       # smoke, unit, регрессионные
```

### 5.1 План миграции (поэтапно, каждый шаг — отдельный коммит + зелёный smoke)
1. **Аддитивный слой `shared/`** — ввести типы/контракты, переиспользовать из модулей
   (без переноса самих модулей). Низкий риск.
2. **`tests/`, `docs/`, `experiments/`** — уже частично созданы аддитивно; наполнять.
3. **`scripts/`** — перенос утилит с правкой путей/импортов и shim-обёртками; модуль за модулем.
4. **`modules/`** — перенос KWE/KGS/TSM/portal. Самый рискованный шаг: правит `_bridge.py`,
   docker-context'ы, относительные импорты, volume-mount'ы. Делать последним, по одному модулю.
5. **`docker/`** — собрать Dockerfile-ы и compose; одновременно починить порты KWE (§4.5).
6. **БД** — только миграции (новые поля профиля/провенанса), без пересоздания (§6, Ф3.3).

### 5.2 Git
Репозиторий сейчас **не под git** (в корне нет `.git`; `is git repo: false`). Рекомендация перед
рефактором — инициализировать git и зафиксировать базовую точку (Gate-вопрос §7).

---

## 6. Риски

| Риск | Где | Митигирование |
|---|---|---|
| Поломка относительных импортов и `_bridge` при переносе в `modules/` | KGS↔TSM namespace-мост | переносить модуль-за-модулем, после каждого — smoke; временные shim-пакеты |
| Рассинхрон μ/σ при смене энкодера BERTScore | калибровка↔инференс | fail-fast по имени энкодера в профиле (Ф2.3) |
| Сайд-эффекты на живую БД `10.36.60.78` | тесты, прогоны | тесты не пишут в БД; миграции вместо пересоздания; бэкап перед DDL |
| Коллизия порта 8080 (kwe/portal) | compose | развести порты при сборке `docker/` (Ф4.3) |
| Отсутствие git-истории | весь репозиторий | init git до структурных правок |
| Нет fastapi/torch/pytest в venv | локальная валидация | dummy/CPU-ядро; полные прогоны — за автором |
| Тяжёлые артефакты в дереве (`.hf_cache`, `*.bin`, `articles_pgdata`) | размер репо | `.gitignore` + `data/` вне VCS |

---

## 7. Открытые вопросы к согласованию (Gate)

1. **Объём Фазы 0 закрыт?** Двигаемся к Фазе 1 (контракты API + Swagger), или сначала
   точечно закрыть «дешёвые» рассогласования Ф2 (веса q_kernel дефолты, `dep_max_depth`,
   опечатка `избыт.`, мёртвый код классификации) аддитивно?
2. **Структура репозитория** (§5): утвердить целевой вид и порядок миграции. До утверждения —
   только аддитивная работа (`shared/`, `tests/`, `docs/`, `experiments/`).
3. **git init** до рефактора — да/нет?
4. **Порт KWE** (§4.5): принять 8008 как канон и завести отдельный публичный порт KWE в UI (Ф4.3)?
5. **Энкодер BERTScore по умолчанию** — `ai-forever/ruRoberta-large` (подтвердить) и нужно ли
   перегенерировать существующие профили `calib_480*` с записью имени энкодера.
6. **Уточнения из брифа** (модели ≤11B; корпус с тэгом «480»; ruT5/mBART/экстрактивные как
   полноценные участники E1) — принять как дефолты пресетов и dummy-валидации.

---

## Приложение. Соответствие задач брифа → файлы

| Задача | Файлы |
|---|---|
| Q single-source | `KGS/src/diagnostics.py`, `TSM/src/q_kernel.py`, `TSM/src/composite_metric.py` |
| `dep_max_depth` | `KWE/src/candidates/generator.py`, `KWE/src/config.py` |
| 4-признаковый KWE | `KWE/src/config.py` (`WeightsConfig`), `KWE/src/ranking/*` |
| Энкодер BERTScore | `KGS/api/server.py:_bertscore_f1_pair`, `TSM/metrics_compute.py`, `diagnostics.CalibrationParams` |
| Промпты | `KGS/src/prompt_library.py`, `KGS/config.yaml` |
| Классы c1..c7 | `KGS/src/diagnostics.py` (`classify*`, `CLASS_NAMES/CODES`) |
| Манифест/раннер E1–E5 | `KGS/runners/**`, `KGS/scripts/{generate,evaluate}.py`, `KGS/results/**` |
| Стенд KWE §4.2 | `KWE-evaluation/**` |
