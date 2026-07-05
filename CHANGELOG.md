# Changelog — AutoRefer (чистая пересборка)

Краткие сводки изменений после каждого обновления (что создано / отредактировано).
Прежний changelog сохранён в `.old/CHANGELOG.md`.

## 2026-07-04

### Portal · корректная сетка факторного перебора + /metrics
- **Сетка конфигураций исследования схлопывает нерелевантные оси (§9).**
  Раньше `build_grid` брал полное декартово произведение, из-за чего
  «без КС × N методов извлечения» плодило N одинаковых прогонов, а «ревизия
  без итерационного алгоритма» давала невозможные конфигурации. Добавлен
  `study._canonicalize` (правила = зависимости UI `syncModeDeps`): **без КС**
  источник терминов и КС-поля θ0 (k, fmt) сбрасываются к базе; **без итераций**
  `revise=False` и `t_max` не варьируется — затем дедупликация по сигнатуре.
  Примеры: use_keywords[нет,да]×4 метода → **5** (было 8); три флага [нет,да] →
  **6** (было 8). `grid_size(base, factors)` считает реальный размер.
- **`POST /api/studies/preview`** — реальный размер сетки для UI (единый
  источник — тот же `build_grid`; БД не нужна). `studies.js`: живой пересчёт
  «Размер сетки» дебаунсом через этот эндпоинт (вместо клиентского произведения).
- **`GET /metrics`** — минимальный Prometheus-эндпоинт (`portal_up`,
  `portal_db_configured`, `portal_info{version}`): снимает шум
  `GET /metrics 404` от внешнего мониторинга.
- **Тесты:** канонизация сетки (5 и 6 из примеров пользователя), превью без БД,
  /metrics. pytest **49** (+1 e2e skip). Проверено живьём в превью.

### KGS · диагностируемость отказа генерации
- **`_RetryingGenerator.generate` скрывал реальную причину.** При сбое
  `_raw_generate` (ollama недоступен / 404 модели / тайм-аут) исключение
  молча глоталось (`except Exception: continue`), а сообщение показывало
  «последний фрагмент: ''» — диагностировать было невозможно. Теперь, если ВСЕ
  попытки завершились исключением, `GenerationError` несёт тип и текст реальной
  ошибки (`… — ConnectError: …` / `Ollama /api/chat вернул 404: …`). Поведение
  и контракт не изменились (GenerationError→502); KGS-тесты 17/17.

### Доработки по итогам тестирования (легенда классов, скорость калибровки, модели)
- **Легенда классов c1…c7 (portal).** `common.js`: `CLASS_INFO` — 7 цветов
  ЕДИНЫ с TSM (`dashboard/styling.CLASS_COLORS`) и названия из
  `q_kernel.CLASS_LABELS`; `classPill` красит по точному цвету класса (было —
  4 условные группы), добавлен `renderClassLegend` + автомонтаж. Сворачиваемая
  легенда «Классы диагноза c1…c7» на консоли, истории, экспериментах и
  исследованиях. Проверено: c1 = `#2ecc71` и т.д., все 7 описаний.
- **Калибровка ускорена (TSM).** Причина медленности: BERTScore считался
  на КАЖДУЮ пару отдельно (по корпусу — тысячи forward-проходов batch=1) +
  CPU-torch по умолчанию. `metrics.bertscore_f1_batch` — один вызов
  `BERTScorer.score` по спискам (bert_score батчит внутри); `calibration.py`
  считает семантику всех пар ОТ–АР одним батчем. Значения идентичны
  поэлементным (проверено на rubert-tiny2). Для сервера: собрать TSM с
  CUDA-torch (`TORCH_INDEX_URL=…/cu121`) и `BERTSCORE_DEVICE=cuda` — главный
  выигрыш. TSM-тесты 7/7·8/8·2/2.
- **Обновление и загрузка моделей (KGS + portal).** KGS `GeneratorService`:
  `_ollama_tags` — реальный список скачанных моделей ollama (`GET /api/tags`,
  фолбэк на статику при недоступности); `load()` для ollama при необходимости
  СКАЧИВАЕТ модель (`POST /api/pull`, `ollama_pull_timeout_s=1800`), а `ensure`
  (прогоны) веса не тянет. Portal: кнопка «🔄 Обновить», перезагрузка списка
  при смене бэкенда, поле «Загрузить модель» → `/api/kgs/load_model` (для
  ollama — pull без `docker compose exec`); на странице исследований —
  «Обновить справочники». KGS-тесты 17/17·17/17, portal 45 (+1 e2e skip).

### Исправления по итогам тестирования на сервере
- **TSM · калибровка падала `OverflowError: int too big to convert`.**
  У токенизатора `ai-forever/ruRoberta-large` `model_max_length` = сентинел
  transformers (VERY_LARGE_INTEGER ≈ 1e30); `bert_score` передавал его в
  `enable_truncation()`, где Rust-usize переполнялся. `src/metrics.py`:
  переход на кэшируемый **`BERTScorer`** (модель энкодера грузится один раз,
  а не на каждую пару — критично для калибровки по корпусу) + `_cap_tokenizer`
  ограничивает `model_max_length` до `max_position_embeddings−2` (512), только
  когда значение «бесконечное». Smoke на rubert-tiny2 — тот же F1=0.7872;
  metrics 7/7, api_diagnose 6/6.
- **Portal · в списке «Модель генерации» отображалось `[object Object]`**
  (консоль и исследования), из-за чего в KGS уходила невалидная модель →
  пустая генерация (502 «не дала приемлемого ответа»). KGS `/models` отдаёт
  `models: [{id, loaded, backend}]`; `run.js`/`studies.js` теперь берут `.id`
  (значение опции — строка id, метка — id + «✓» для загруженных).
  `DummyKGSClient.models` приведён к реальной форме (объекты ModelInfo),
  контрактный тест сверяет `id`. pytest 45 (+1 e2e skip без PG).

### KWE · веб-интерфейс (замена Streamlit)
- **Новый UI** `web/index.html` (vanilla JS, без сборки) — отдаётся самим
  сервисом на корне `/` (как в KGS; `FileResponse`). Четыре вкладки:
  **Извлечение** (выбор метода из `/methods` с параметрами и доступностью,
  таблица терминов + CSV/JSON), **Сравнение методов** (`/bulk`, колонки
  результатов бок о бок), **Пакетная обработка** (`/batch` + список задач с
  живым прогресс-баром и отменой), **Оценка методов** (`/evaluation` →
  таблица метод×метрика + экспорт). Русский интерфейс, единый тёмный стиль
  с KGS.
- **`app.py`:** UI на `/` (вне OpenAPI-схемы), информация о сервисе
  перенесена на `GET /info` (модель ServiceInfo). Прочие эндпоинты и их
  форматы без изменений.
- **Удалён старый Streamlit-GUI** (`modules/KWE/GUI/`, сервис `kwe-gui` и
  порт 8501); `docker-compose.yml` монтирует `./web` в контейнер kwe,
  один сервис на :8008.
- **Проверено вживую** (preview): извлечение dep_tree (20 терминов с
  признаками и origin), сравнение бейзлайнов tfidf/rake/yake бок о бок,
  рендер всех четырёх вкладок; ошибок в консоли нет. Тесты **62/62**
  (+1: UI на `/`, `/info` в схеме).

### Проект · корневой docker-compose.yaml + README.md со схемами
- **`docker-compose.yaml` (корень):** общий стенд всех сервисов — `db`
  (postgres:17, том `data/articles_pgdata`, 5534→5432), `kwe` (8008,
  bind-mount кода+MODELS+data), `kgs` (8010) + `ollama` (11434, веса в
  `modules/KGS/ollama_models`), `tsm` (8020) + `tsm-dashboard` (8050),
  `portal` (8080, контекст сборки — корень), `kwe-gui` (8501, профиль `demo`).
  Внутри сети адреса по имени (`kwe:8008`, `db:5432`, …); DSN — общий якорь;
  GPU-блоки и `WITH_GENERATOR`/`WITH_BERTSCORE` — через env. Валидирован
  `docker compose config`.
- **`README.md` (корень, проектный):** состав системы, метод, порты/env,
  быстрый старт, структура репозитория, тесты. **9 схем** (Mermaid, проверены
  парсером — 9/9): структурная схема ПС и декомпозиция портала (ГОСТ 19.701-90),
  диаграммы вариантов использования, последовательности, потоков данных (ДПД),
  состояний прогона и интерфейса (UML), ER-схема БД. Раздел «Соответствие ГОСТ»
  (ЕСПД 19.701-90 / 19.402-78).

### Portal · Ф6 — задел движка экспериментов Главы 4 (§9) — ФИНАЛ брифа
- **`src/study.py`**: `build_grid` (декартово произведение осей §9 —
  тройка флагов режима, модель, бэкенд, профиль, источник терминов, θ0-оси
  ι/f/k/τ/s, T_max → список нормализованных RunConfig), `config_signature`
  (стабильный хэш для идемпотентности), `run_study` — конфигурация → эксперимент
  над выборкой через **`run_experiment` (§5, не переписан)**; `study_summary`
  (агрегаты **модель × режим**: Q̄, доля c1, средние z по осям, среднее итераций,
  доля досрочной остановки).
- **Идемпотентность/возобновляемость (§9):** конфигурация сопоставляется с уже
  существующим экспериментом под исследованием по сигнатуре — завершённые
  пропускаются; в `experiments.run_experiment` добавлен `skip_existing` (пропуск
  документов с готовым элементом). `aggregate_items` считает итог по всем
  элементам (корректно при пропусках). `POST …/resume` перезапускает по
  сохранённому дизайну, ничего не пересчитывая.
- **Провенанс (§9):** каждый элемент хранит полную RunConfig (модель/бэкенд/θ0/
  профиль/термины); строка исследования — дизайн, выборку, размер сетки, версию
  портала и снимок доступности сервисов.
- **Экспорт (§8):** `results.write_study_tables` — сводка модель×режим в
  **CSV / Markdown / LaTeX + summary.json** в `results/study_<id>/`. Рисунки
  Главы 4 строит дашборд TSM из этих машиночитаемых сводок (portal не рисует).
- **Миграция `2026_07_portal_study.sql`** (вид прогона `study`); `ensure_schema`
  применяет список миграций. Иерархия study → experiment(конфигурация) →
  experiment_item(документ).
- **API:** `POST /api/studies` (build_grid+валидация, 400 пустая выборка/сетка,
  422 неизвестная ось), `GET /api/studies/{id}` (+ живая сводка),
  `…/export.csv`, `POST …/resume`. version `0.7.0-phase6`, OpenAPI **20 операций**.
- **UI:** `studies.html` + `studies.js` (маршрут `/studies`) — конструктор
  факторного дизайна (базовая конфигурация + оси: флаги режима tri-state, модели/
  профили/методы чекбоксами, T_max и θ0 через запятую, ι/f мультиселектом),
  живой пересчёт размера сетки, детали (прогресс, сводная таблица модель×режим,
  экспорт CSV, возобновление, провенанс). Навигация «Исследования» на всех
  страницах.
- **Тесты:** `test_study.py` (сетка, сигнатура, прогон, **идемпотентный resume**,
  сводка модель×режим, экспорт таблиц — 10/10) + e2e-исследование против PG
  (2×2 сетка, провенанс, сводка, CSV, resume без дублей). **pytest 52/52.**
  Проверено живьём: исследование над сеткой 2×2 (модель×режим) × 3 документа =
  12 элементов → done, 4 группы сводки, CSV, живой пересчёт сетки; консоль чистая.
- **Все фазы брифа portal (Ф0–Ф6) выполнены.** Приложение оркеструет сквозной
  сценарий и эксперименты на готовых сервисах; результаты — в БД и CSV;
  калибровка через TSM; индикаторы и гейтинг работают; portal не считает метрики
  и не грузит модели.

## 2026-07-03

### Portal · Ф5 — индикаторы доступности и гейтинг операций (§7)
- **`web/common.js`:** реактивный слой поверх опроса `/api/services` —
  `onServices(cb)` (страницы подписываются, единый источник опроса без
  дублирования), `serviceUp(data, name)` (доступен при статусе ok/dummy;
  unavailable/error/not_configured — недоступен). Слушатели вызываются после
  каждого refresh; индикаторы в шапке — как и раньше (с Ф2).
- **Гейтинг консоли (`run.js` `applyGating`):** генерация (прогон и эксперимент)
  требует **KGS + TSM + БД** — при недоступности кнопки блокируются с понятным
  сообщением (кто именно недоступен и зачем нужен). Без **KWE** режим «с
  ключевыми словами» принудительно выключен и заблокирован (нотис), но прогон
  без КС остаётся доступным. Гейтинг не переопределяет кнопку во время активного
  прогона (`runActive`) и восстанавливается по завершении.
- **Гейтинг калибровки (`calibration.js`):** запуск требует **TSM + БД**; иначе
  кнопка заблокирована с сообщением.
- **Бэкенд уже деградирует штатно** (с прошлых фаз): недоступный сосед → 502
  (UpstreamError), БД → 503; гейтинг — превентивный слой UX поверх этого.
- version `0.6.0-phase5`. Тесты без изменений (**pytest 41/41**). Проверено
  живьём (portal-dummy-db): подача синтетических статусов в `applyGating` —
  TSM/KGS/БД вниз → генерация заблокирована с сообщением; KWE вниз → «с КС»
  выключен, генерация доступна; калибровка гейтится по TSM/БД; восстановление
  возвращает доступность. Консоль без ошибок. **Базовое приложение (Ф0–Ф5)
  готово; остаётся задел движка Главы 4 (Ф6, §9).**

### Portal · Ф4 — управление калибровкой через TSM (§6)
- **`src/calibration.py`**: `run_calibration(db, tsm, cal_id, params)` —
  start → TSM `/calibrate` → finish/fail (UpstreamError → fail). Калибровка
  ПРИНАДЛЕЖИТ TSM: portal лишь задаёт параметры и выборку пар ОТ–АР
  (фильтр source/tag) и зовёт сервис; метрики и пороги не считает.
- **`src/tasks.py`**: `_tsm_client` + `run_calibration_task` — фоновая задача
  (вызов долгий, BERTScore по корпусу; своё соединение с БД). Калибровка не
  отменяется на полпути — один синхронный upstream-вызов, TSM его не прервать.
- **API:** `POST /api/calibrations` живой (202, kind='calibration', параметры
  передаются в TSM как есть — passthrough, владелец контракта TSM); статус/итог
  через `GET /api/runs/{id}`; готовый профиль сразу в `/api/profiles` и в
  настройках диагностики (§4). version `0.5.0-phase4`.
- **UI:** `calibration.html` + `calibration.js` (маршрут `/calibration`) — форма
  параметров (source/tag/encoder/label/h_sem/h_comp/beta/alpha/kfold/bootstrap
  по swagger TSM; пустые = дефолты TSM), запуск с индикацией статуса, список
  калибровок из БД (автообновление незавершённых), перечень готовых профилей
  с деталями. Навигация «Калибровка» на всех страницах.
- **`common.js`:** `renderResult` теперь ветвится по виду прогона — калибровка
  (profile_id/corpus_size/outliers/method/normality_p) и агрегат эксперимента
  (total/mean_q/share_c1/by_class/CSV), чтобы детали в истории были осмысленны.
- **Тесты:** `test_calibration.py` (FakeDB + Dummy/Failing TSM: параметры
  passthrough, успех→профиль, недоступность→error — 2/2) + e2e-калибровка
  против PG (202→done, kind, profile_id, провенанс). **pytest 41/41.**
  Проверено живьём (portal-dummy-db + tsm-db): калибровка #62 → done, профиль
  `dummy-profile` виден в /api/profiles; страница, список, детали отрисованы;
  консоль чистая. Тестовые строки убраны.

### Portal · Ф3 — пакетные эксперименты над выборкой (§5) + CSV (§8)
- **`src/experiments.py`**: `resolve_selection` (явные id | фильтры
  source/tag/limit), `run_experiment` — каждый документ выборки прогоняется
  тем же оркестратором (§3) как `experiment_item` под родительским
  `experiment`; прогресс (всего/обработано/ошибок/текущий) и агрегаты
  (mean_q, share_c1, by_class) в БД; **мягкая отмена** на границе документа
  (текущий дорабатывается, оставшиеся не запускаются — отменённый сохраняет
  частичный итог через `db.set_result`, статус не перетирается). Провенанс §9:
  строка эксперимента хранит и конфигурацию, и выборку (`wrap_experiment_config`).
- **`src/results.py`**: `build_rows`/`rows_to_csv`/`write_experiment_csv` —
  per-document CSV (класс, Q, z по осям, тайминги, ошибка) из БД в `results/`;
  регенерируется в любой момент, даже после перезапуска.
- **API:** `POST /api/experiments` (202, resolve+валидация непустой выборки,
  400 за пустую), `GET /api/experiments/{id}` (эксперимент + элементы),
  `GET /api/experiments/{id}/export.csv` (FileResponse). `db.set_result`.
  version `0.4.0-phase3`, OpenAPI **16 операций**.
- **UI:** кнопка «Запустить эксперимент над выборкой» в консоли (вкладка
  «Из корпуса») → редирект на страницу экспериментов; `experiments.html` +
  `experiments.js` — список с прогрессом и автообновлением незавершённых,
  детали (агрегаты, разбивка по классам, таблица документов, CSV-скачивание,
  провенанс). Навигация «Эксперименты» на всех страницах.
- **Тесты:** `test_experiments.py` (FakeDB: резолв выборки, прогон N
  документов, учёт ошибок отдельных документов, мягкая отмена, агрегаты, CSV —
  6/6), e2e-эксперимент против PG (202→done, элементы, провенанс, CSV-выгрузка;
  400 за пустую выборку). **pytest 39/39.** Проверено живьём (portal-dummy-db +
  tsm-db): эксперимент #45 над 3 документами → done, mean_q 0.9, доля c1 1.0,
  разбивка c1×3, CSV скачивается; страница и детали отрисованы; консоль чистая.
  Тестовые данные из БД и `results/` убраны.

### Portal · Ф2 — операторский интерфейс (§4) + история из БД
- **`web/` (vanilla JS, без сборки; решение Gate):** консоль запуска
  (`index.html` + `run.js`) со всем набором настроек §4 — источник документа
  (новый текст с очисткой | публикация из корпуса с фильтрами source/tag/limit),
  три бинарных флага режима + пресеты E1–E5 (только выставляют флаги, свободный
  выбор — базовый), модель+бэкенд из `/api/kgs/models`, θ0 (ι/f из
  `/api/kgs/registries` + свои тексты instruction_text/format_template, k/τ/s,
  T_max для итерационного), источник терминов из `/api/kwe/methods` с
  динамическим рендером параметров метода, профиль TSM из `/api/profiles`.
  UI-зависимости: ревизия и T_max — только итерационный режим; источник
  терминов — только при use_keywords.
- **Живой прогон:** submit → `POST /api/runs` → поллинг статуса с индикацией
  шага (подготовка/извлечение/генерация) → результат (реферат, класс c1…c7
  цветным pill, Q, z, тайминги, термины, таблица траектории) + мягкая отмена.
- **История (`history.html` + `history.js`, маршрут `GET /history`):** таблица
  прогонов из БД с фильтрами вид/статус, клик → детали (тот же рендер
  результата + разворачиваемая конфигурация-провенанс).
- **`common.js`:** индикаторы сервисов, палитра классов, единый `renderResult`
  (переиспользуется консолью и историей). `styles.css` — светлая/тёмная тема.
- **API:** маршрут `/history`; version `0.3.0-phase2` (JSON-контракт не менялся,
  14 операций). Тест `test_pages_and_assets_served` (обе страницы + ассеты).
  **pytest 31/31.** Проверено живьём (portal-dummy-db + tsm-db): заполнение
  формы → прогон #22 done, класс c1, 15 терминов, траектория; история и
  детали отрисованы; светлая/тёмная тема; консоль без ошибок. Тестовые строки
  из БД убраны.

### Portal · Ф1 — сквозной сценарий одного документа + фон (§3)
- **`src/orchestrator.py`**: сценарий §3 — (опц.) очистка `TextCleaner` →
  сохранить/найти публикацию (новый текст → `source='portal'`; из БД →
  `clean_text or full_text`) → KWE `/extract` → термины в БД
  (`add_extracted_keywords`, метод по конвенции KWE) → KGS `/summarize`
  (однопроходно, `use_feedback=False`) либо `/iterate` (итерационно, явные
  флаги) → фиксация итога. Тайминги каждого шага (`clean_s`/`extract_s`/
  `generate_s`/`total_s`), текущий шаг в `progress`, мягкая отмена на
  границах шагов (KGS-вызов не рвётся). `revise` только для итерационного
  пути; без КС — KWE пропускается, keywords=[].
- **`src/tasks.py`**: фоновая задача (FastAPI BackgroundTasks, без брокеров) —
  своё соединение с БД (psycopg не шарится между потоками), статусы только в
  `portal_runs`. Модульные Dummy/HTTP клиенты переиспользуются.
- **API:** `POST /api/runs` — 202+run_id (публикация проверяется до принятия:
  404 за несуществующую), фоновая задача; `POST /api/runs/{id}/cancel` —
  мягкая отмена (200 / 404 / 409 для завершённых); без DB_DSN оба → 503.
  version `0.2.0-phase1`, OpenAPI 14 операций.
- **Тесты:** `test_orchestrator.py` (FakeDB + записывающие Dummy: оба пути
  генерации, без КС, ошибка апстрима → error+тайминги, отмена между шагами,
  очистка нового текста — 6/6), `test_e2e_run.py` (живой POST→фон→done→итог+
  термины в БД, cancel-цикл 200/409/404, 404 за несуществующую публикацию —
  3/3 против tsm-db; SKIP без PG, чистит за собой). **Всего pytest 30/30.**

### Portal · Ф0 — каркас и клиенты (Gate: план согласован)
- **Решения Gate:** JSON API (FastAPI) + статический vanilla JS в `web/`;
  код в **`portal/` в корне** (не modules/); БД **строго по `DB_DSN`**
  (без remote-first авторежима data/db.py). Порт портала **8080**; канон
  KWE — **8008** (в брифе `kwe:8000` — устарело).
- **Создан `portal/`**: `src/config.py` (pydantic-settings: KWE/KGS/TSM_URL,
  DB_DSN, таймауты под долгие вызовы, PORTAL_*_DUMMY), `src/schemas.py`
  (контракт: `RunConfig` — три флага режима с именами KGS, use_feedback=false
  = однопроходная; preset E1–E5 — только метка провенанса; θ0 — зеркало KGS
  Theta; калибровка — свободный объект, владелец TSM), `src/clients/`
  (тонкие httpx-клиенты KWE/KGS/TSM по их openapi + Dummy-заглушки + фабрики;
  в KGS передаются явные флаги, mode не шлём), `src/db.py` (data/db.py вверх
  по дереву + `PortalDB`: строгий DSN, `ensure_schema` из файла миграции,
  CRUD portal_runs, `mark_interrupted` на старте), `src/health.py` (пинг
  /health + SELECT 1), `src/api.py` (рабочие: /health, /api/services,
  /api/publications, /api/runs GET, справочники-прокси KWE/KGS/TSM; 501 до
  фаз: POST /api/runs (Ф1), /api/experiments (Ф3), /api/calibrations (Ф4);
  UpstreamError→502, psycopg.Error→503), `web/index.html` (индикаторы).
- **Миграция `data/migrations/2026_07_portal_runs.sql`** — единая таблица
  прогонов (single | experiment | experiment_item | calibration; parent_id,
  config/result/progress JSONB, статусы включая interrupted; идемпотентна,
  применяется порталом на старте). **`data/db.py`:** аддитивный
  `list_publications` (лёгкий список без полных текстов, has_clean /
  has_author_abstract) для выбора подвыборки.
- **Тесты:** `test_contracts.py` (TestClient на заглушках: OpenAPI, индикаторы,
  прокси, валидация RunRequest/RunConfig, 501/422/503), `test_clients.py`
  (httpx.MockTransport: состав payload, отбрасывание None, разбор ответов и
  ошибок), `test_db_runs.py` (живой CRUD-цикл portal_runs против локального
  postgres; SKIP без БД; чистит за собой). Инфраструктура: `Dockerfile`
  (лёгкий, контекст = корень), `requirements.txt` (пины как KGS/TSM),
  `scripts/export_openapi.py`, README, launch-конфиг `portal-dummy`,
  `.gitignore` + `portal/results/`.

### KWE · Ф5 — оценка методов извлечения (§6 брифа) — ФИНАЛ брифа
- **`src/evaluation/`**: `matching.py` (режимы **exact / lemma / partial**,
  жадное 1:1 сопоставление; перенос FuzzyMatcher из KWE-evaluation, леммы —
  общий кэш pymorphy3), `metrics.py` (**P@k / R@k / F1@k, MAP, Coverage**;
  значения сверены вручную в тестах), `runner.py` (прогон по БД: авторские
  КС vs извлечённые по методам; сводная таблица + экспорт **CSV / Markdown /
  LaTeX** + summary.json в `results/evaluation/<ts>/`).
- **Coverage формально определён в README**: доля авторских КС, покрытых
  ПОЛНЫМ списком извлечённых терминов (без усечения по k) — «потолок
  полноты» метода; отличие от R@k задокументировано.
- **API `POST /evaluation`** (синхронный, как велит §7): выборка
  source/tag/limit, выбор методов (по умолчанию — все найденные в БД),
  match_mode, k_values, форматы экспорта; 422 за неверный режим/формат.
  CLI: `scripts/evaluate.py`. OpenAPI: **10 операций**.
- База сравнения одинакова для всех методов (документы с авторскими КС;
  отсутствующие термины метода = нули), `docs_covered` показывает полноту
  прогона; методы без данных в БД → `missing_methods` (сначала `/batch`).
- **Тесты 61/61** (13 новых: матчинг, метрики вручную, прогон на
  FakeDatabase, экспорт, API). `modules/KWE/results/` — в .gitignore.
- **Все фазы брифа KWE (Ф0–Ф5) выполнены.** Боевые прогоны `/batch` +
  `/evaluation` по корпусу 480 — за автором при доступной БД.

### KWE · Ф4 — пакетная обработка корпуса из БД (§5 брифа) + фикс DSN
- **`data/db.py` (общий слой): исправлена remote-first ловушка** — явно
  переданный DSN теперь уважается СТРОГО (без скрытого ухода записи в живую
  БД); fallback remote→local только у `Database()` без аргументов
  (семантика всех существующих вызывателей сохранена: везде паттерн
  `Database(args.dsn) if args.dsn else Database()`).
- **`src/batch.py`**: `BatchRunner` — фоновые задачи (threading, без брокеров),
  статус/прогресс (processed/skipped/failed, текущая публикация), мягкая
  отмена, `overwrite` (иначе пропуск уже обработанных), `limit` (подвыборка),
  явный `dsn`. Термины → `publication_keywords` (source='extracted',
  вес = оценка) с привязкой к `extraction_methods` (name = имя метода
  реестра). Логика переиспосована из `scripts/batch_extract.py` (без
  интерактивного `input()`). `src/db.py` — реэкспорт data/db.py с поиском
  `data/` вверх по дереву.
- **API:** `POST /batch` (202 + task_id), `GET /batch`, `GET /batch/{id}`,
  `POST /batch/{id}/cancel` (409 для завершённых); 404/400 за неизвестный/
  недоступный метод до запуска фона; dep_tree в списке методов требует
  инициализированного сервиса (503). OpenAPI: **9 операций**.
- **Тесты 48/48**: BatchRunner на FakeDatabase (два метода, skip/overwrite,
  limit, пустой текст, отмена, падение БД), API-цикл, юнит-тест DSN-фикса
  (psycopg.connect подменён — сеть не используется). Регрессия не менялась.
- ⚠ Read-only smoke к живой БД не прошёл по среде: удалённый сервер рвёт
  соединение, локального postgres нет (fallback-цепочка отработала штатно).
  Боевой прогон `/batch` по корпусу 480 — за автором при доступной БД
  (начать с `limit: 5`).

### KWE · Ф3 — единый интерфейс методов извлечения (§4 брифа)
- **`src/extractors/`**: `base.py` (интерфейс `BaseExtractor`: текст+параметры →
  `ExtractedTerm` (термин, нормализованная форма, оценка [0,1], мета);
  лемматизация pymorphy3), `dep_tree.py` (обёртка над существующим сервисом —
  логика ядра НЕ дублируется, полный результат без потерь), `baselines.py`
  (перенос из KWE-evaluation: **tfidf, rake, yake, textrank, spacy, keybert,
  rutermextract**; ленивая загрузка, параметры per-request; RAKE — сентенизация
  razdel вместо nltk punkt). BM25 отложен до Ф5 (ценен в корпусном режиме).
- **API:** `ExtractRequest` + `method`/`top_k`/`params` (`config_overrides` —
  легаси-синоним params для dep_tree); **`GET /methods`** (доступность +
  параметры + причина недоступности); ошибки: 404 неизвестный метод,
  400 недоступный. `/bulk` — метод на каждый запрос. OpenAPI: 6 операций.
- **Единый формат результата** всех методов = прежний `ExtractionOutput`
  (surface_form/canonical_lemma_form/score/features/origin) — обратная
  совместимость GUI/портала сохранена, ответ dep_tree не изменился.
- **requirements.txt:** + yake, rake-nltk, rutermextract (лёгкие бейзлайны);
  keybert/spacy — опциональны (комментарий для docker-сборки).
- **Тесты 33/33** (регрессия не менялась; +13 юнит-тестов интерфейса и API).
  Проверено вживую на uvicorn:8008: `/methods`, `/extract` method=rake и
  method=dep_tree (params), 404 для неизвестного метода.

## 2026-07-02

### KWE · Ф2 — OpenAPI/Swagger и README
- **API-модели с описаниями и примерами** (`kwe_types.py`): ExtractRequest,
  KeywordOutput, ExtractionOutput + новые BulkResponse, HealthResponse,
  ServiceInfo; `/config` отдаёт типизированный `ExtractionConfig` (его поля =
  допустимые ключи `config_overrides`).
- **`app.py`:** summary/description/tags у всех эндпоинтов; понятные коды —
  422 (некорректные `config_overrides`), 503 (модели ещё грузятся), 500;
  общее описание метода в шапке Swagger.
- **Экспорт спецификации:** `scripts/export_openapi.py` →
  `modules/KWE/docs/api/kwe.openapi.json` (5 операций; стиль как у KGS).
- **README переписан:** метод (пайплайн из 6 шагов), быстрый старт
  (docker 8008 / WSL venv / Python API / CLI), таблицы API и конфигурации,
  статус опциональных компонентов (слияние 0.95, ML-ранжер off), тесты.
- **Проверено вживую:** uvicorn на 8008 — `/health` (models_loaded=true),
  `/docs` 200, `/extract` возвращает термины. Тесты **12/12** (регрессия
  не менялась; + 4 теста живости `/docs` и полноты схемы).

### KWE · Ф1 — исправления и чистка (§3 брифа) + бэкенды эмбеддингов
- **§3.2:** `src/types.py` → `src/kwe_types.py` (затенение stdlib), 21 импорт.
- **Ленивые импорты** fasttext/lightgbm/joblib: сервис импортируется и работает
  без них (понятная деградация, проверено симуляцией отсутствия пакетов).
- **§3.5:** порог слияния — единый источник в конфиге (канон **0.95**);
  мёртвый дефолт 0.85 из `semantic_merge()` убран.
- **Новое (решение Gate): выбор модели эмбеддингов** — `embedding_backend:
  fasttext | transformers` (`cointegrated/rubert-tiny2` / `ai-forever/ruBert-base`
  через `embedding_model_name`); fastText-путь численно идентичен прежнему.
- **§3.1 доп.:** `dep_max_depth` валидируется (1–10). Stanza — оффлайн
  (`download_method=None`). `@app.on_event` → lifespan. Порт compose → **8008**.
- **Чистка:** `Untitled-1.txt`, дубликаты download-скриптов, print/закомментированный
  код; единый логгер `src/utils/logging.py` (без дублирования через root).
- **Тесты 8/8:** регрессия (ядро + слияние, фикстуры НЕ менялись) + юнит-тесты
  конфига и бэкендов (rubert-tiny2 из HF-кэша).
- Коммиты: `73bbfe7`, `8bd41e6`, `3e8ef2a`, `abe3056`.

### KWE · Ф0 — ревизия, регрессионный тест, план (Gate)
- **Инвентаризация по брифу KWE:** §3.1 (глубина из конфига) и §3.3
  (4-признаковый канон) уже были исправлены ранее; §3.2 (`types.py`), ленивые
  импорты fasttext/lightgbm, порт 8008, DSN-ловушка `data/db.py` — в работу Ф1+.
  Находка: в `modules/KWE-evaluation/` готовые бейзлайны §4 и метрики §6 — план
  переноса в KWE.
- **Регрессионный тест** (`modules/KWE/tests/`): эталонный вход → 20 терминов;
  две фикстуры — ядро без слияния и полный дефолт (fastText, порог 0.95).
  `pytest tests -q` из `modules/KWE` — **2 passed**.
- **venv `.auref` пополнен:** razdel, stanza 1.11, pytest, yake, rake-nltk,
  rutermextract, scikit-learn, lightgbm, fasttext-wheel → ядро KWE впервые
  запускается локально. `MODELS/stanza` возвращён из-под root (chown).
- **Решения Gate:** слияние ВКЛ/порог 0.95 (настраиваемый) + выбор модели
  эмбеддингов (fastText | rubert-tiny2/base); удалённая БД + фикс DSN;
  перенос KWE-evaluation внутрь KWE.
- **План фаз Ф0–Ф5:** `modules/KWE/docs/plan.md` — на согласование.

### KGS · Ф8 — доработки UI/UX и мультибэкенд (по замечаниям)
- **UI** (`web/index.html`): начальные θ0 (ι/f — реестр + «своё»; k/τ/s) и три
  флага режима + пресеты E1–E5; колонки z-отклонений, времени итерации и
  разворачиваемых текстов итераций (в т.ч. неудачных).
- **`GET /deps`** — probe доступности TSM/KWE; UI блокирует поля (без TSM —
  только однопроходная; без KWE — ключевые слова). KWE probe опционален
  (`KWE_URL`), функционально KGS KWE не зовёт.
- **Мультибэкенд:** `backend` — поле запроса `/iterate`/`/summarize`/`/load_model`
  и `?backend=` у `/models`; `GeneratorService` кэширует по `(backend, model)`.
- **Кэш Transformers** → `modules/KGS/transformers_models/` (в `.gitignore`).
- **Контракт (аддитивно):** `Theta.instruction_text`/`format_template` (override
  θ0), `IterationRecord.seconds/gen_seconds/diag_seconds`, `DepsResponse`,
  `HealthResponse.backend`. Фикс: `clamp_theta` сохраняет override θ0.
- **Тесты 68/68**; проверено вживую (превью). version `0.2.0-phase8`, OpenAPI 7 оп.

## 2026-07-01

### KGS · Ф7 — Docker + сервис в compose (финал)
- **`docker-compose.yaml`** (доработан заказчиком): `kgs` + отдельный сервис
  `ollama` (bind-mount весов `./ollama_models`, **GPU через `deploy` nvidia**);
  TSM снаружи. `Dockerfile` — `ARG WITH_GENERATOR` (образ с torch).
- **`scripts/demo.sh`** — демо-прогон против живого сервиса (`/health`, `/iterate`
  E2/E4/E5 с печатью r*, причины останова и сводки траектории).
- **`.gitignore`:** `modules/KGS/ollama_models/` (GGUF-веса вне VCS).
- **Приёмка §10 закрыта:** цикл зовёт TSM `/diagnose` на каждой итерации, ведёт
  H, возвращает best-so-far; E1–E5 — только конфигурация; математики метрики в
  KGS нет; Swagger/web/Docker-стенд рабочие. Заглушки 63/63. version `0.1.8-phase7`.
- **Все фазы KGS Ф0–Ф7 выполнены.**

### KGS · Ф6 — минимальный web-интерфейс
- **`web/index.html`** (vanilla JS, без сборки): ввод текста/режима/модели/
  профиля/терминов → реферат r* + сводка траектории (итерация, класс, Q, θ,
  действие π). Оценку/диаграммы не строим — это дашборд TSM (бриф §8).
- **`api.py`:** `GET /` отдаёт страницу (`include_in_schema=False`; OpenAPI = 6
  операций). `.claude/launch.json` (`kgs-dummy`, uvicorn в WSL) для превью.
- **Проверено вживую:** форма → `/iterate` → реферат и таблица траектории
  отрисованы (классы, действия π). `test_ui_served` 14/14. Регрессия **63/63**.
  version `0.1.7-phase6`.

### KGS · Ф5 — API целиком (живые эндпоинты)
- **`api.py`:** `/summarize` (однопроходный), `/iterate` (цикл → best-so-far +
  траектория H), `/load_model` — **живые** (было 501). Подключены
  `GeneratorService` (Transformers/Ollama/dummy) и клиент TSM. Ошибки upstream → 502.
- **Персистентность (§7):** r* → `abstracts` (θ/K/Q/stop_reason в `keywords_config`,
  строго по `DB_DSN`) при `publication_id`; метрики r* пишет TSM (повторный
  `/diagnose` с обоими id); траектория H → JSON `runs/` (`trajectory_file`).
- **Фикс политики:** `apply_policy` клампит s в полный коридор до конструирования
  Theta (падало при агрессивном Δw). Сквозной `/iterate` на dummy для E1–E5 — ок.
- **Тесты:** contracts переведён на живые эндпоинты (13/13). Регрессия **62/62**.
  version `0.1.6-phase5`.

### KGS · Ф4 — пресеты E1–E5 поверх цикла
- **Реализован** `modes.resolve_run_config(IterateRequest) → ResolvedRun`:
  пресет `mode` → три флага (ручные значения перекрывают, §5); θ0 (явный из
  запроса — уважается+clamp; иначе дефолт, формат из use_keywords); t_max из
  запроса/конфига; проброс модели/профиля/терминов/publication_id. Единый цикл
  один — меняется только конфигурация.
- **Тесты:** `test_modes.py` **6/6**. Регрессия всех суит **60/60**.
- `api` version `0.1.5-phase4` (`/iterate`,`/summarize` пока 501 — сборка в Ф5).

### KGS · Ф3 — политика π и итерационный цикл
- **Реализован** `modules/KGS/src/policy.py`: `apply_policy` — таблица c1…c7 →
  действие (§4) с адаптивным Δk∝|z| и механизмами устойчивости (осцилляция →
  смягчение, застой → смена формата, c7 → сброс/ротация). Всё через `clamp_theta`.
- **Реализован** `modules/KGS/src/loop.py`: `run_loop` — единый цикл
  (build_prompt→generate→TSM `/diagnose`→траектория H→останов→политика),
  **best-so-far** r*, условия останова (c1/ранний Q/T_max/стагнация/stuck-θ),
  флаги use_keywords/use_feedback/revise (E5). z/class/Q — только от TSM.
- **`modes.py`:** `ResolvedRun` (вход цикла); `config.q_early_stop`.
- **Тесты:** `test_policy.py` **12/12**, `test_loop.py` **8/8** (на
  DummyGenerator + управляемой заглушке TSM). Регрессия всех суит **54/54**.
- `api` version `0.1.4-phase3` (`/iterate`,`/summarize` пока 501 — сборка в Ф5).

### KGS · Ф2 — шаблон запроса T(d,K,θ)
- **Реализован** `modules/KGS/src/prompt.py` (бриф §2): `build_prompt(θ,d,K)` →
  `[system, user]` (система = инструкция ι из реестра; пользователь = целевая
  длина s + текст d + блок первых k терминов K в формате f). **Backend-агностично**
  — чат-шаблон применяет генератор (Transformers/Ollama). `build_revise_prompt`
  — режим ревизии E5 (передача предыдущего реферата). Реестры 6/6 — с Ф0.
- **Тесты:** `test_prompt.py` **7/7** (сборка, отбор первых k, FMT_NONE/глоссарий,
  длина из θ/дефолта, ревизия + отказ на пустом черновике). Регрессия 27/27.
- `api` version `0.1.3-phase2`.

### KGS · Ф1.5 — бэкенд Ollama (отдельный сервис)
- **`generator.py`:** общая база `_RetryingGenerator` (контроль длины + обработка
  отказов) + **`OllamaGenerator`** (HTTP `/api/chat`, чат-шаблон на стороне
  Ollama, маппинг параметров в `options`). `GeneratorService` выбирает бэкенд по
  `KGS_BACKEND` (`transformers`|`ollama`|`dummy`). Логика цикла/политики/шаблона —
  **без изменений** (модель за швом `Generator`).
- **`config.py`:** `backend`, `ollama_url`/`ollama_model`/`ollama_keep_alive`/
  `ollama_timeout_s`/`ollama_seed`. **`/health`** отдаёт `backend`.
- **`docker-compose.yaml`:** отдельный сервис `ollama` (том весов, GPU опц.); KGS
  по умолчанию `KGS_BACKEND=ollama`, KGS-образ лёгкий; TSM — снаружи.
- **Оговорка (Глава 4):** бэкенд+квантование влияют на Q → фиксируются в
  траектории/`keywords_config`.
- **Тесты:** `test_generator.py` **16/16** (маппинг options, разбор ответа,
  ретрай, перечни моделей, отказ на неизвестном backend). Контракт 11/11.

### KGS · Ф1 — интерфейс генератора + загрузка модели
- **Реализован** `modules/KGS/src/generator.py` (бриф §3): `TransformersGenerator`
  за единой сигнатурой `generate(messages, decoding)` — ленивая загрузка
  `AutoModelForCausalLM`/`AutoTokenizer` (bfloat16, устройство из конфига,
  `revision` фиксирует версию весов), чат-шаблон модели, контроль длины из
  `θ.target_words`, обработка отказов генерации (пустой/короткий/не тот
  язык/исключение → повтор без расхода итерации; `GenerationError`). torch/
  transformers импортируются только в `load()`.
- **`GeneratorService`** — ленивый перечень/выбор/загрузка модели (для `/models`
  и `/load_model`); dummy-режим без весов. Заменил `ModelRegistry`.
- **`config.py`** — параметры загрузки/отказов (`revision`, `trust_remote_code`,
  `gen_max_retries`, `gen_lang`, `generation_timeout_s`, …).
- **Тесты:** `tests/test_generator.py` **11/11** без torch (длина из target_words,
  язык/длина, повторы при отказе, DummyGenerator, GeneratorService). Регрессия
  контракта 11/11.
- **Корневой `.env.example`:** `TSM_URL` 8050→**8020** (порт API `/diagnose`).
- `/summarize`, `/iterate`, `/load_model` — остаются `501` до Ф3/Ф5; механизм
  загрузки готов и протестирован.

### KGS · Ф0 — каркас сервиса и контракт (Gate)
- **Создан** `modules/KGS/` (чистая пересборка с нуля; старый код — `.old/KGS/`).
  KGS отвечает только за реферирование и работу с локальной LLM; вся математика
  метрики/калибровки — в TSM (зовём `/diagnose`). Термины `K` передаёт portal.
- **src:** `config` (pydantic-settings: модель, устройство, θ-области Θ, T_max,
  декодирование, `TSM_URL`, `DB_DSN`, порт 8010, флаги заглушек), `schemas`
  (контракт `/summarize`, `/iterate`, `/models`, `/load_model`, `/registries`;
  θ=(k,f,ι,τ,s), класс через алиас `class`), `registries` (**рабочие** 6
  инструкций + 6 форматов из брифа §12.2), `tsm_client` (**рабочий** HTTP-клиент
  `/diagnose` + `DummyTSMClient`), `generator` (интерфейс + `DummyGenerator`;
  Transformers — скелет Ф1), `policy` (**рабочие** таблица π и `clamp_theta`;
  адаптивная политика — скелет Ф3), `modes` (**рабочие** пресеты E1–E5 +
  `resolve_flags`: пресет+ручные флаги; полное разрешение — скелет Ф4), `prompt`
  и `loop` (скелеты Ф2/Ф3), `db` (**рабочие** запись r* в `abstracts` строго по
  `DB_DSN` + экспорт траектории H в JSON `runs/`), `api` (FastAPI; `/health`,
  `/models`, `/registries` рабочие; `/summarize`/`/iterate`/`/load_model` → 501).
- **Создано:** `tests/test_contracts.py` (plain-скрипт), `scripts/export_openapi.py`
  → `docs/api/kgs.openapi.json`, `Dockerfile` (`ARG WITH_GENERATOR`),
  `docker-compose.yaml` (только KGS; TSM снаружи по `TSM_URL`), `requirements.txt`
  (+ `requirements-generator.txt`), `README.md`, `CHANGELOG.md`.
- **Решения Ф0:** режимы E1–E5 — пресеты поверх трёх флагов (флаги/θ0/модель —
  вручную); траектории — JSON-файл в `runs/` (формат = `IterateResponse`), r* —
  в `abstracts` (θ/Q/stop_reason в `keywords_config`), схему БД не трогаем до
  портала; KWE не зовём; БД строго по `DB_DSN`. Gate перед Ф1.

## 2026-06-29

### TSM · дашборд — доработки UI (итерации)
- **Раунд 1 (7 правок):** раздельные кнопки «Калибровать»/«Показать модели» («колонок»
  вынесен из параметров калибровки); сгруппированные сворачиваемые чекбоксы моделей
  (по версии ≈ методу KWE); α на вкладке «Ядро и проба» с живым пересчётом q_thr/ν;
  настраиваемый `h_lex` (деф. 1) — в ядре, калибровке (`build_profile`, `CalibrateRequest`)
  и UI; график эталонного распределения ОТ–АР; точка реферата на нём в «Ручном анализе»;
  3D — группировка по МОДЕЛЯМ.
- **Раунд 2:** Q̄ и доля c1 в заголовках карточек моделей и эталонного графика;
  развёрнутая панель документа с разворачиваемыми текстами (оригинал + рефераты),
  новый DSN-strict ридер `db.read_document_texts`.
- `dashboard/data.py`: `calibrate`/`classify_df`/`axis_thresholds` (разнесены калибровка
  и классификация). `tests/test_dashboard.py` — 7/7; сервер поднимается (index/layout 200).

### TSM · Ф5 — дашборд (Dash + Plotly)
- **Создан** `modules/TSM/dashboard/` (часть TSM, порт 8050): `app.py` (3 вкладки —
  «Анализ моделей» / «Ядро и проба» / «Ручной анализ»), `figures.py` (density-сетка
  по моделям, формы ядра, интерактивная проба, 3D — всё через наш `q_kernel`),
  `data.py` (живая калибровка через `build_profile` + классификация; пересчёт и
  перезапись метрик в БД), `styling.py` (палитра c1…c7, имена метрик, переключение
  символы↔слова), `__main__.py`.
- **`db.py`:** `read_metrics_dataframe` (OT-AR/OT-SR), `list_metric_names`,
  `list_models`, `read_text_pairs` — строго по `DB_DSN`.
- **`requirements-dashboard.txt`**; Dockerfile `ARG WITH_DASHBOARD` + `EXPOSE 8050`;
  compose-сервис `tsm-dashboard` (тот же образ `tsm-app`).
- **Фикс сборки образа (root cause):** `tsm-app` падал на старте
  (`TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'`).
  Цепочка: `dash` 4.x ЖЁСТКО зависит от `mcp` → `sse-starlette` → `starlette` 1.x,
  что перебивало пин и ломало `fastapi 0.115` (новый starlette убрал `on_startup`).
  Фикс: `dash>=2.17,<3` (+`plotly<6`) в `requirements-dashboard.txt` (убирает
  mcp/sse-starlette) и точные `fastapi==0.115.0`+`starlette==0.38.6` в `requirements.txt`.
  **Проверено реальной сборкой полного образа:** starlette 0.38.6 (Required-by: fastapi),
  dash 2.18.2, `import src.api; import dashboard.app` — OK.
- **`tests/test_dashboard.py`** (4/4): layout, живая калибровка+классы c1…c7,
  plotly-фигуры, разрешение имён метрик. Регрессия **42/42**.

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
