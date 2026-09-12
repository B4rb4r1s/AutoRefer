# Changelog — KGS

Формат: краткие записи по фазам (бриф §10, §11). KGS пишется заново, чисто;
старый код — только справка (`.old/KGS/`). Никакой математики метрики/калибровки
в KGS — она в TSM.

## 2026-07-28 — оценка от ИСХОДНОЙ цели длины (не уплывшей политикой)

Итерационный цикл слал в TSM `/diagnose` текущую `theta.target_words`, которую
меняет корректирующая политика. Из-за этого финальные Q/класс мерялись
относительно раздутой цели: реферат нужной (исходной) длины на поздней итерации
ошибочно оценивался как слишком короткий.

- `loop.py`: диагностика использует `run.theta0.target_words` (исходная цель
  оператора); генерацию политика по-прежнему раздувает (`theta.target_words`).
- Затрагивает ТОЛЬКО ось сжатия (lex/sem/align нормируются корпусом и от цели не
  зависят; но агрегат Q включает q_comp — он и был искажён).
- Тест `test_eval_target_is_original_not_drifted`; KGS loop 10/10.

## 2026-07-29 — поддержка английского языка в реферировании (ru|en)

Реферирование теперь двуязычное; выделение терминов (KWE) не трогается.
EN-режим — однопроходный, БЕЗ диагноза TSM (метрика калибрована под русский);
структура заложена так, чтобы EN-диагностику можно было добавить позже.

### Изменено (аддитивно; ru — поведение прежнее)
- **`registries.py`**: английские версии всех 6 инструкций ι и 6 форматов f
  (ключи общие); `get_instruction`/`render_keywords` принимают `lang`.
- **`prompt.py`**: английские «шапки» запроса (одно- и ревизия); `build_prompt`/
  `build_revise_prompt` принимают `lang` (ru|en).
- **`generator.py`**: языковой контроль вывода стал по-запросным
  (`decoding['lang']`): ru → кириллица, en → латиница; отбраковка ответа не на
  целевом языке. `_is_acceptable(text, decoding)`.
- **`schemas.py`**: `lang` (ru|en, дефолт ru) в `SummarizeRequest`/`IterateRequest`;
  `profile_id` стал опциональным (обязателен для ru — диагноз); поля диагноза
  (`z`/`class`/`q`, `best_q`/`reached_target`) опциональны — пусты при en.
- **`modes.py`/`loop.py`**: `ResolvedRun.lang`/`diagnose`; при `diagnose=False`
  (en) цикл делает один проход, НЕ зовёт TSM, диагноз пуст, `stop_reason=
  single_pass`. `_decoding_for` прокидывает `lang`.
- **`api.py`**: `/summarize`,`/iterate` уважают `lang`; для en — без КС, без
  записи метрик в TSM; 422, если `lang=ru` без `profile_id`.
- **Тесты:** EN-гейт генератора, английские промпты/реестры, однопроходный цикл
  без диагноза (TSM не вызывается) — все суиты зелёные (80). OpenAPI переэкспортирован.

## 2026-07-28 — форвардинг целевой длины в TSM /diagnose

Замыкает исправление TSM «summary target size» на стороне цикла генерации:
раньше заданная оператором целевая длина `s` доходила до KGS (генерация), но
**не передавалась в TSM `/diagnose`** — TSM нормировал ось сжатия по корпусному
среднему, и короткий реферат при большой цели ошибочно получал «недостаточное
сжатие» вместо «избыточного».

### Изменено (аддитивно, обратносовместимо)
- `tsm_client.py`: у `diagnose(...)` (Protocol / HttpTSMClient / DummyTSMClient)
  добавлен параметр `target_words: Optional[int] = None`; HttpTSMClient кладёт
  его в payload только при наличии. DummyTSMClient честно нормирует ось сжатия
  от цели (`μ_comp = target_words / слов(оригинал)`) — поведение совпадает с TSM.
- `loop.py`: цикл передаёт `target_words=theta.target_words` текущей итерации
  (None, если оператор не задал цель, — TSM тогда остаётся на корпусном среднем).
- Тесты: `test_loop.py` — `ScriptedTSM` принимает `target_words`; новый
  `test_target_words_forwarded_to_tsm` (проброс цели / отсутствие подстановки).
  Все суиты зелёные (contracts 17, generator 23, prompt 8, policy 12, loop 9,
  modes 6).

## [0.2.0-phase8] — 2026-07-02 — Ф8: доработки UI/UX и мультибэкенд

По замечаниям заказчика. Ядро цикла/политики/контракт TSM не менялись; правки —
аддитивные (обратносовместимые).

### Добавлено / изменено
- **UI (`web/index.html`) — начальные θ0 и режимы вручную (п.1):** поля ι/f
  (выбор из реестра + «своё»), k/τ/s; три флага `use_keywords`/`use_feedback`/
  `revise` + пресеты E1–E5 (пресет проставляет флаги, ручная правка → «ручной»).
- **UI — z-отклонения (п.4), время итерации (п.3), тексты итераций (п.5):** в
  таблице траектории колонки z (lex/sem/comp), `t, с`, и разворачиваемый
  «показать» с текстом каждой итерации (в т.ч. неудачных).
- **Проверка доступности сервисов (п.2):** эндпоинт `GET /deps` (probe
  TSM/KWE `/health`); UI блокирует поля — без TSM только однопроходная (флаги
  обратной связи/ревизии), без KWE — ключевые слова. KWE probe опционален
  (только если задан `KWE_URL`); KGS функционально KWE не зовёт.
- **Переключение бэкенда (п.6а):** `backend` — поле запроса `/iterate`,
  `/summarize`, `/load_model` и параметр `GET /models?backend=`. `GeneratorService`
  стал мультибэкендным (кэш по `(backend, model)`); UI — выпадашка бэкенда.
- **Кэш Transformers в проект (п.6б):** `hf_cache_dir` → `modules/KGS/
  transformers_models/` (аналог `./ollama_models`, персист через `./:/app`);
  добавлено в `.gitignore`.
- **Контракт (аддитивно):** `Theta.instruction_text`/`format_template` (override
  ι/f, только для θ0; при коррекции политика — штатные реестры); `IterationRecord.
  seconds/gen_seconds/diag_seconds`; `Backend` литерал; `DepsResponse`;
  `HealthResponse.backend`. version `0.2.0-phase8`, OpenAPI — 7 операций.
- **Фикс:** `clamp_theta` теперь сохраняет override-поля θ0 (иначе кастомные ι/f
  терялись до сборки промпта) — найдено на живом превью.
- **Тесты:** +`/deps`, кастомная θ0, мультибэкенд, тайминг, custom-prompt.
  Всего **68/68**; проверено вживую (превью): θ0/флаги/z/время/тексты/бэкенд.

## [0.1.8-phase7] — 2026-07-01 — Ф7: Docker + сервис в compose (финал)

Автономный стенд KGS как отдельного модуля; демонстрационный прогон. Закрывает
общую приёмку брифа §10.

### Добавлено / изменено
- `docker-compose.yaml` (доработан заказчиком): `kgs` (сборка с
  `WITH_GENERATOR=1`, CUDA-индекс torch) + отдельный сервис `ollama` (образ
  `ollama/ollama`, bind-mount весов `./ollama_models`, **GPU через `deploy`
  reservations nvidia**); TSM — снаружи (`TSM_URL`). `Dockerfile` — `ARG
  WITH_GENERATOR` (default 1) для образа с torch.
- `scripts/demo.sh` — демо-прогон против живого сервиса: `/health` + `/iterate`
  для E2/E4/E5 с печатью реферата r*, причины останова и сводки траектории.
- `.gitignore`: `modules/KGS/ollama_models/` (GGUF-веса, вне VCS).
- README: раздел «Запуск» (стенд `kgs`+`ollama`, `ollama pull`, `demo.sh`, GPU),
  статус Ф7, все фазы отмечены выполненными. version `0.1.8-phase7`.

### Приёмка (бриф §10)
- `/iterate` выполняет цикл, на каждой итерации зовёт TSM `/diagnose`, ведёт
  траекторию H, возвращает best-so-far и причину останова; E1–E5 — только
  конфигурация; в KGS нет ни строки математики метрики/калибровки; Swagger живой;
  web-демо работает; автономный Docker-стенд собирается. Заглушки — 63/63.

## [0.1.7-phase6] — 2026-07-01 — Ф6: минимальный web-интерфейс

Демонстрационная страница (бриф §8); оценку/диаграммы не строим — это дашборд TSM.

### Добавлено / изменено
- `web/index.html` — самодостаточная страница (vanilla JS, без сборки): ввод
  текста (+ опц. режим E1–E5 / модель / профиль / термины / T_max), кнопка
  «Реферировать» → показ реферата r* и краткой сводки траектории (итерация,
  класс c1…c7, Q, θ, действие π). Значения класса/Q — от TSM.
- `api.py`: `GET /` отдаёт страницу (`FileResponse`, `include_in_schema=False` —
  OpenAPI остаётся 6 операций). version `0.1.7-phase6`.
- `.claude/launch.json` — конфиг `kgs-dummy` (uvicorn в WSL, dummy-режим) для
  локального превью.
- Проверено вживую (preview): `GET /`, `/health`, `/models` — 200; форма →
  `/iterate` → реферат + таблица траектории (классы c5, действия π) отрисованы.
- `tests/test_contracts.py`: `test_ui_served` (GET / = 200 html, `/` не в
  OpenAPI). **14/14**. Регрессия всех суит **63/63**.

## [0.1.6-phase5] — 2026-07-01 — Ф5: API целиком (живые эндпоинты)

Цикл соединён с эндпоинтами; сквозной путь проверен на заглушках без GPU/TSM.

### Добавлено / изменено
- `api.py`: `/summarize` (однопроходный: `use_feedback=False`, T_max=1 →
  `SummarizeResponse`), `/iterate` (`resolve_run_config` → `run_loop` →
  `IterateResponse`), `/load_model` (`GeneratorService.load`) — **живые** (было
  501). Подключены единый `GeneratorService` (ленивая загрузка/выбор модели) и
  клиент TSM (`build_tsm_client`: реальный или dummy). Ошибки генератора/TSM →
  502. version `0.1.6-phase5`.
- **Персистентность (бриф §7):** при `publication_id` r* пишется в `abstracts`
  (тип `machine`, θ/K/Q/stop_reason/flags в `keywords_config`) строго по
  `DB_DSN`; метрики r* пишет TSM (повторный `/diagnose` с обоими id, best-effort);
  полная траектория H — в JSON-файл `runs/` (путь в ответе `trajectory_file`).
- `schemas.LoadModelResponse`; `config.runs_dir` управляется `KGS_RUNS_DIR`.
- `tests/test_contracts.py`: `test_endpoints_501` заменён живыми
  `test_load_model_live`/`test_summarize_live`/`test_iterate_live` (dummy);
  траектории — во временный каталог. **13/13**. Регрессия всех суит **62/62**.
- Исправление политики: `apply_policy` клампит s в полный коридор [lo,hi] ДО
  конструирования Theta (ранее нижняя граница проверялась только схемой → падение
  при агрессивном Δw). Сквозной `/iterate` на dummy отработал для E1–E5.

## [0.1.5-phase4] — 2026-07-01 — Ф4: пресеты E1–E5 поверх цикла

Единый цикл — один; меняется только конфигурация запуска (ResolvedRun).

### Добавлено / изменено
- `modes.py` (тело вместо скелета): `resolve_run_config(IterateRequest) →
  ResolvedRun` — разворачивает пресет `mode` в три флага через `resolve_flags`
  (ручные значения перекрывают пресет, бриф §5); собирает θ0 (явный из запроса
  уважается и клампится в Θ; иначе дефолт, формат f выводится из use_keywords:
  FMT_NONE без КС, иначе f0); t_max из запроса/конфига; проброс модели, профиля,
  терминов, publication_id. `default_theta` — стартовый θ0 из конфига.
- `api` version `0.1.5-phase4` (эндпоинты `/iterate`,`/summarize` пока 501 — Ф5).
- Тесты: `test_modes.py` **6/6** (флаги+формат по E1–E5, ручной override,
  дефолт без пресета, уважение и clamp явного θ0, t_max, проброс полей).
  Регрессия всех суит **60/60**.

## [0.1.4-phase3] — 2026-07-01 — Ф3: политика π и итерационный цикл

Реализованы корректирующая политика и единый цикл; математики метрики нет
(z/class/Q — от TSM). Проверено end-to-end на заглушках без GPU и без TSM.

### Добавлено / изменено
- `policy.py` (тело вместо скелета): `apply_policy(θ, class, z, class_history)` —
  таблица c1…c7 → действие (бриф §4) с адаптивным Δk∝|z|, механизмами
  устойчивости (осцилляция → смягчение шага; застой → смена формата; c7 → сброс
  в θ_safe, при повторе — ротация формата и разогрев τ). Любой результат через
  `clamp_theta` (гарантия θ∈Θ). Работает со строковыми классами от TSM.
- `loop.py` (тело вместо скелета): `run_loop(generator, tsm_client, run, settings)`
  — единый цикл (build_prompt→generate→TSM /diagnose→траектория H→условия
  останова→политика). Условия: c1 / ранний Q (`q_early_stop`) / T_max /
  стагнация / stuck-θ. **best-so-far** r*=argmax Q. Флаги: use_keywords (нет КС →
  пустой K), use_feedback (нет → T_max=1), revise (E5 → предыдущий реферат).
- `modes.py`: `ResolvedRun` (dataclass) — вход цикла (флаги+θ0+t_max+профиль);
  `resolve_run_config` из IterateRequest остаётся Ф4.
- `config.py`: `q_early_stop` (порог раннего останова по Q; None → выкл). `api`
  version `0.1.4-phase3` (эндпоинты `/iterate`,`/summarize` пока 501 — сборка Ф5).
- Тесты: `test_policy.py` **12/12** (все классы, осцилляция/застой/сброс, clamp),
  `test_loop.py` **8/8** (однопроходный, best-so-far, target/T_max/стагнация/
  stuck-θ, use_keywords, ревизия E5, форма ответа). Регрессия всех суит **54/54**.

## [0.1.3-phase2] — 2026-07-01 — Ф2: шаблон запроса T(d,K,θ)

Реализован `prompt.py` (бриф §2); реестры 6/6 готовы с Ф0. Математики метрики нет.

### Добавлено / изменено
- `prompt.py` (тело вместо скелета): `build_prompt(θ, d, K)` собирает
  `[system, user]` — система = инструкция ι из реестра, пользователь = целевая
  длина s (из θ или дефолт инструкции) + текст d + блок первых k терминов K в
  формате f. **Backend-агностично**: чат-шаблон применяет генератор (Transformers
  `apply_chat_template` / Ollama на сервисе). `build_revise_prompt(...)` — режим
  ревизии E5 (передаёт предыдущий реферат для направленной доработки); та же
  система ι, пользовательский шаблон с черновиком. FMT_NONE → без терминов.
- `api` version `0.1.3-phase2`.
- `tests/test_prompt.py` — **7/7 PASS**: сборка, отбор первых k, FMT_NONE/
  FMT_GLOSSARY, длина s (θ/дефолт), ревизия + отказ на пустом черновике.
  Регрессия: contracts 11/11, generator 16/16.

### Решения Ф2
- Ревизия E5 переиспользует те же 6 инструкций (система = ι, выбранная
  политикой), а «доработай черновик» — в пользовательском шаблоне. Отдельный
  реестр edit-инструкций из `.old` не вводим (проще; бриф §12.2 — 6+6).

## [0.1.2-phase1.5] — 2026-07-01 — Ф1.5: бэкенд Ollama (отдельный сервис)

Второй бэкенд генерации без изменения логики цикла — благодаря изоляции модели
за интерфейсом `Generator` (Ф1).

### Добавлено / изменено
- `generator.py`: общая база `_RetryingGenerator` (контроль длины из θ + обработка
  отказов) — переиспользуется бэкендами; **`OllamaGenerator`** (HTTP `/api/chat`,
  чат-шаблон применяет сам Ollama, маппинг `decoding` → `options`, `num_predict`
  как верхний лимит длины); `TransformersGenerator` переведён на общую базу.
  `GeneratorService` выбирает бэкенд по `settings.backend`
  (`transformers`|`ollama`|`dummy`), ленивая загрузка.
- `config.py`: `backend`, `ollama_url` (`OLLAMA_URL`), `ollama_model`,
  `ollama_keep_alive`, `ollama_timeout_s`, `ollama_seed`.
- `schemas.HealthResponse` + `api`: поле `backend`; version `0.1.2-phase1.5`.
- `docker-compose.yaml`: сервис `ollama` (образ `ollama/ollama`, том весов, GPU
  опц.), KGS по умолчанию `KGS_BACKEND=ollama` и `OLLAMA_URL=http://ollama:11434`;
  TSM по-прежнему снаружи.
- `tests/test_generator.py` — **16/16** (добавлены: маппинг `options`, разбор
  ответа Ollama, наследование ретрая, перечень моделей ollama/transformers без
  загрузки, отказ на неизвестном backend). Контракт 11/11.

### Решения Ф1.5
- Бэкенд/квантование **влияют на Q** → фиксируются в траектории/`keywords_config`
  как переменная эксперимента (Глава 4). Ollama-модели именуются тегами
  (`qwen2.5:7b-instruct`), а не HF-repo id.
- Логика цикла/политики/шаблона/схем/БД — **без изменений**: бэкенд за швом.

## [0.1.1-phase1] — 2026-07-01 — Ф1: интерфейс генератора + загрузка модели

Реализован интерфейс генератора (бриф §3); математики метрики по-прежнему нет.

### Добавлено / изменено
- `generator.py` (тело вместо скелета): **рабочий** `TransformersGenerator` —
  ленивая загрузка `AutoModelForCausalLM`/`AutoTokenizer` (dtype bfloat16,
  устройство из конфига, `revision` фиксирует версию весов для
  воспроизводимости), чат-шаблон модели, декодирование параметрами из конфига
  (τ управляется циклом), реальный контроль длины из `θ.target_words`
  (`_resolve_length`), обработка отказов генерации (пустой/короткий/не на
  целевом языке/исключение → повтор с теми же параметрами БЕЗ расхода итерации;
  `GenerationError` после исчерпания) — техническая обработка, не диаг-класс.
  Тяжёлые импорты (torch/transformers) — только внутри `load()`.
- `GeneratorService` — ленивая загрузка/выбор модели (перечень для `/models`,
  `ensure`/`load` для `/load_model`, Ф5); dummy-режим без весов. Заменил
  `ModelRegistry`; `api.py` `/health` и `/models` используют сервис.
- `config.py` — параметры загрузки (`revision`, `trust_remote_code`, `hf_token`)
  и обработки отказов (`gen_max_retries`, `gen_min_chars`, `gen_lang`,
  `gen_lang_min_ratio`, `generation_timeout_s`). version `0.1.1-phase1`.
- `tests/test_generator.py` — **11/11 PASS** без torch: расчёт длины из
  target_words (+пол), проверка языка/длины, повтор при отказе, исключение →
  повтор, отказ после исчерпания, DummyGenerator, GeneratorService (перечень,
  ленивость). Регрессия контракта — 11/11.
- Корневой `.env.example`: `TSM_URL` 8050→**8020** (порт API `/diagnose`, а не
  дашборда).

### Решения Ф1
- Реальная модель/GPU не гоняется здесь — валидируется автором на сервере
  (бриф §11); тесты — на заглушках и чистой логике.
- `/summarize`, `/iterate`, `/load_model` остаются `501` до своих фаз (Ф3/Ф5);
  механизм загрузки готов и протестирован через `GeneratorService`.

## [0.1.0-phase0] — 2026-07-01 — Ф0: каркас + контракт (Gate)

Каркас сервиса без тяжёлой логики. Контракт `/summarize` и `/iterate`
зафиксирован; опирается на финальный контракт TSM `/diagnose`.

### Добавлено
- Структура `modules/KGS/` (src / tests / scripts / web / Docker).
- `config.py` — настройки на pydantic-settings (модель, устройство, θ-области Θ,
  T_max=5, параметры декодирования из `.old`, `TSM_URL`, `DB_DSN`, порт 8010),
  флаги заглушек `KGS_DUMMY` / `KGS_TSM_DUMMY`.
- `schemas.py` — pydantic-контракт всех эндпоинтов (минимум полей, §6): `Theta`
  с границами Θ, `SummarizeRequest/Response`, `IterateRequest/Response`,
  `IterationRecord`, сервисные модели. Диагностический класс — через алиас `class`.
- `registries.py` — **рабочие** реестры 6 инструкций и 6 форматов (тексты из
  брифа §12.2), рендер блока терминов, доступ по ключу.
- `tsm_client.py` — **рабочий** `HttpTSMClient` (POST `/diagnose` по контракту
  TSM) + детерминированный `DummyTSMClient` (заглушка без реальной методики).
- `generator.py` — интерфейс `generate(messages, decoding)`; **рабочий**
  `DummyGenerator`; `TransformersGenerator` — **скелет** (Ф1); `ModelRegistry`.
- `policy.py` — **рабочие** таблица π (класс→действие, §4) и `clamp_theta`
  (гарантия θ∈Θ); адаптивная `apply_policy` — **скелет** (Ф3).
- `modes.py` — **рабочие** пресеты E1–E5 и `resolve_flags` (пресет + ручные
  флаги `use_keywords`/`use_feedback`/`revise`, явные перекрывают пресет);
  полный `resolve_run_config` — **скелет** (Ф4).
- `prompt.py` (шаблон T(d,K,θ) → Ф2) и `loop.py` (цикл, best-so-far, условия
  останова → Ф3) — **скелеты** с сигнатурами и константами причин останова.
- `db.py` — **рабочие** запись r* в `abstracts` (тип `machine`) строго по
  `DB_DSN` (без remote-first) и экспорт траектории H в JSON-файл (`runs/`).
- `api.py` — FastAPI: `/health`, `/models`, `/registries` рабочие;
  `/summarize`, `/iterate`, `/load_model` → `501`. Живой Swagger. version
  `0.1.0-phase0`.
- `scripts/export_openapi.py` → `docs/api/kgs.openapi.json`.
- `tests/test_contracts.py` — контрактные тесты (health, состав OpenAPI, алиас
  `class`, границы Θ, реестры 6/6, `resolve_flags` E1–E5 + override,
  dummy-генератор/dummy-TSM, 501-заглушки, clamp в Θ, экспорт траектории).
  Запуск как plain-скрипт (pytest в venv нет).
- `requirements.txt` (лёгкие) + `requirements-generator.txt` (Transformers/torch,
  Ф1), `Dockerfile` (`ARG WITH_GENERATOR`), `docker-compose.yaml` (только KGS;
  TSM — снаружи по `TSM_URL`), `README.md`.

### Решения Ф0
- Объём прохода — только Ф0 (Gate перед Ф1).
- **KWE не зовём** — термины `K` всегда передаёт portal (уточнение брифа §12.1).
- **Режимы E1–E5 — пресеты** поверх трёх флагов; флаги, θ0 и модель настраиваются
  вручную (по требованию заказчика).
- **Траектории** — JSON-файл в `runs/` (формат = `IterateResponse`), r* — в
  `abstracts` (θ/Q/stop_reason в `keywords_config`); схему БД не трогаем до
  появления схемы портала.
- **Compose** — только KGS, TSM снаружи (`TSM_URL`).
- **БД** — строго по `DB_DSN`, без remote-first подключения `data/db.py`.
