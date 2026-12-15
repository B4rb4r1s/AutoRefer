# KGS — итерационное реферирование локальной LLM

Самостоятельный сервис итерационного реферирования научных текстов локальной
языковой моделью с диагностической обратной связью. **KGS отвечает только за
реферирование и работу с моделью.** Вся математика метрики и калибровки — в
**TSM**; KGS зовёт TSM `/diagnose` и использует класс c1…c7, метрику Q и
z-отклонения как сигнал для корректирующей политики. Ключевые термины `K` всегда
передаёт **portal** (KGS не зовёт KWE напрямую).

Принцип: **чем проще, тем лучше** — один цикл на все режимы, один клиент метрики
(TSM), минимум полей в API, синхронные вызовы.

> **Статус: готово (Ф0–Ф7 + Ф8-доработки).** API + web + Docker-стенд
> (`kgs` + `ollama`, TSM снаружи, GPU) + demo-скрипт. Единый цикл зовёт TSM
> `/diagnose` на каждой итерации, ведёт траекторию H, возвращает рекорд Q, выдачу R0/R1 и
> причину останова; E1–E5 — только конфигурация; математики метрики в KGS нет.
> Ф8 (по замечаниям): в UI — ручные θ0 и флаги, z/время/тексты итераций,
> переключение бэкенда, гейтинг по доступности TSM/KWE (`/deps`). Сверх брифа:
> облачный бэкенд `openrouter`, реферирование на английском (`lang=en`,
> однопроходно без диагноза). См. `CHANGELOG.md`.

## Структура

```
src/
  config.py       # настройки: модель, устройство, θ-области Θ, T_max, декодирование,
                  #   TSM_URL, DB_DSN, порт 8010                          (реализовано)
  schemas.py      # pydantic-контракт /summarize, /iterate, /models, ...  (реализовано)
  registries.py   # реестры инструкций (6) и форматов (6) — ресурсы       (реализовано)
  tsm_client.py   # клиент TSM /diagnose + DummyTSMClient                 (реализовано)
  generator.py    # интерфейс генератора: Transformers / Ollama / Dummy   (реализовано, Ф1/Ф1.5)
  prompt.py       # шаблон T(d,K,θ), чат-шаблон, ревизия (E5)             (реализовано, Ф2)
  policy.py       # π (класс→действие), адаптивные шаги, clamp в Θ         (реализовано, Ф3)
  loop.py         # цикл, условия останова, best-so-far, траектория       (реализовано, Ф3)
  modes.py        # пресеты E1–E5 → флаги + θ0 (resolve_run_config); ResolvedRun  (реализовано, Ф4)
  db.py           # запись r* в abstracts (DSN-strict) + JSON-экспорт H   (реализовано)
  api.py          # FastAPI-эндпоинты                                     (реализовано)
scripts/export_openapi.py   # выгрузка openapi.json в docs/api/
tests/                      # контракт, генераторы, промпт, политика, цикл, пресеты, openrouter
web/index.html  # минимальный демо-интерфейс (GET /)                      (реализовано, Ф6)
runs/           # JSON-экспорт траекторий (runtime)
Dockerfile, docker-compose.yaml   # автономный стенд KGS; TSM — снаружи (TSM_URL)
```

## Контракт API (бриф §6)

| Метод | Путь | Вход | Выход |
|------|------|------|-------|
| POST | `/summarize` | `original_text, keywords, profile_id, [theta, model, backend, publication_id, aspect]` | `summary, class, q, z, model, [abstract_id]` |
| POST | `/iterate` | `original_text, keywords, profile_id, [mode E1–E5 \| use_keywords/use_feedback/revise, theta0, t_max, selection_strategy, max_generation_requests, seed, repeat, model, backend, publication_id, aspect]` | `selected_summary, selected_q, best_summary, best_q, accounting, stop_reason, trajectory (H; class, q, z, seconds, theta), resolved, model, [abstract_id, trajectory_file]` |
| GET  | `/models?backend=` · POST `/load_model` | — / `model, [backend]` | перечень / загрузка модели (по бэкенду) |
| GET  | `/registries` | — | id инструкций (6) и форматов (6) |
| GET  | `/deps` | — | доступность TSM/KWE + список бэкендов (для UI) |
| GET  | `/health` | — | `status, backend, model, dummy, tsm_url, db` |

**Режимы E1–E5 — пресеты поверх трёх флагов** (`use_keywords`, `use_feedback`,
`revise`); флаги можно задавать вручную, явные значения перекрывают пресет
(`modes.resolve_flags`). Стартовый θ, модель и **бэкенд** (`transformers`|
`ollama`|`dummy`) — на запрос.

**θ = (k, f, ι, τ, s)** (бриф §2): `k∈[5,30]` (15), `f`/`ι` из реестров (6/6),
`τ∈[0.1,0.9]` (0.3), `s` — коридор `[0.5·s₀, 2·s₀]≥50`, `s₀=150`. Границы держит
`policy.clamp_theta`. Для θ0 доступны override `instruction_text` (свой текст ι) и
`format_template` (свой шаблон f с `{keywords}`). При коррекции они сохраняются.
Шаблон `user_template` используется в запросах без черновика.

**Политика kgs-v2.** Для выдачи читайте `selected_*`. Поля `best_*`
всегда отражают рекорд Q. Отбор `selection_strategy` по умолчанию R0.
При R1 приоритет имеют кандидаты c1. Оба режима выбирают первый максимум.
`max_generation_requests` действует на весь прогон, включая вложенные
повторы. Сервисное ограничение `KGS_MAX_GENERATION_REQUESTS` нельзя повысить
из запроса. Для независимого повтора измените `repeat`. Подробности и команда
архивной проверки приведены в [техническом отчёте](../../docs/kgs-audit.md).

Swagger — `/docs`; экспорт схемы — `python scripts/export_openapi.py` →
`docs/api/kgs.openapi.json`.

Передайте `aspect`, например `"поршневые двигатели"`, чтобы сфокусировать
реферат и его ревизии на этой предметной области. Один запрос создаёт реферат
по одной области. Для русского языка TSM оценивает результат по полной статье.
При записи в БД область сохраняется в `abstracts.aspect`. Portal применяет
миграцию при запуске. При автономной работе KGS с существующей БД примените
[миграцию `abstracts.aspect`](../../data/migrations/2026_11_aspect_abstracts.sql).

## Бэкенды генерации (Ф1 / Ф1.5)

Модель изолирована за одним интерфейсом `generate(messages, decoding) -> str`
(`generator.py`), поэтому бэкенд выбирается конфигом `KGS_BACKEND` и не влияет на
цикл/политику/шаблон:

| `KGS_BACKEND` | Что | Веса | Образ KGS |
|---|---|---|---|
| `transformers` | локальные веса в образе (bfloat16, `revision` фиксирует версию) | в образе/кэше | тяжёлый (torch) |
| `ollama` | генерация в **отдельном сервисе** Ollama по HTTP (`/api/chat`) | в контейнере ollama | лёгкий |
| `openrouter` | облачный **OpenAI-совместимый** API (`/chat/completions`); сменой `OPENROUTER_URL` — OpenRouter/OpenAI/Together/vLLM | у провайдера | лёгкий |
| `dummy` (`KGS_DUMMY=true`) | детерминированная заглушка | — | лёгкий |

**Облачный бэкенд (`openrouter`).** Ключ — строго из окружения
(`OPENROUTER_API_KEY`, в образ/код не вшивается); модель по умолчанию —
`OPENROUTER_MODEL`; перечень для выбора в UI — курируемый CSV
`KGS_OPENROUTER_MODELS` (иначе встроенный `DEFAULT_OPENROUTER_MODELS`; каталог
провайдера меняется — указывайте доступное под вашим ключом). Листинг моделей
(`/models?backend=openrouter`) ключа не требует; сама генерация — требует
(иначе понятная ошибка). Класс `OpenAICompatGenerator` наследует общую базу
`_RetryingGenerator` (контроль длины `target_words → max_tokens`, ретраи).

> **Научная оговорка:** бэкенд и квантование (Ollama по умолчанию — GGUF, а
> Transformers — bf16) **влияют на числа Q**; облачные модели вдобавок
> **недетерминированы и версионируются на стороне провайдера**. Всё это
> фиксируется в траектории/`keywords_config` как часть конфигурации
> эксперимента — для честного сравнения локальных и облачных технологий (Глава 4).

## Запуск

**Локально (dev, лёгкий, dummy без модели/TSM):**
```bash
pip install -r requirements.txt
KGS_DUMMY=true KGS_TSM_DUMMY=true uvicorn src.api:app --reload --port 8010   # из modules/KGS
```

**Автономный стенд (Docker; Ollama рядом, TSM — снаружи), бэкенд Ollama:**
```bash
docker compose up -d --build                              # kgs (:8010) + ollama (:11434)
docker compose exec ollama ollama pull qwen2.5:7b-instruct  # один раз, качает веса
curl -s localhost:8010/health                            # backend/model/tsm_url/db
# Демо-прогон (E2/E4/E5) против живого сервиса:
bash scripts/demo.sh http://localhost:8010 <profile_id>
```
GPU для Ollama — секция `deploy` в compose (нужен nvidia-container-toolkit).
Веса Ollama персистятся в `./ollama_models` (bind-mount, вне VCS).

Для `/iterate` KGS должен достучаться до TSM `/diagnose` с профилем `profile_id`.
Офлайн-демо цикла **без TSM**: поднять KGS c `KGS_TSM_DUMMY=true`. Веб-интерфейс —
`http://<host>:8010/`.

Вариант «Transformers в образе KGS» (без сервиса Ollama): образ уже собирается с
`WITH_GENERATOR=1` (CUDA-индекс torch через `TORCH_INDEX_URL`) — задать
`KGS_BACKEND=transformers`.

**Тесты** (из `modules/KGS`, через venv `.auref` в WSL):
```bash
../../.auref/bin/python -m pytest tests -q
```

## Важные заметки

- **Единственный источник метрики — TSM.** KGS не считает метрики и не знает про
  ROUGE/BERTScore; шлёт TSM два текста + `profile_id`, получает `z, class, q`.
- **Безопасность БД.** `src/db.py` открывает соединение **строго по `DB_DSN`** и
  НЕ переиспользует `data/db.py` (там `conn` сначала пробует живую удалённую БД).
  KGS пишет только машинные рефераты (`abstracts`, тип `machine`); метрики — TSM.
- **Траектории** (бриф §7, §12.4): полная H → JSON-файл в `runs/` (формат =
  `IterateResponse` как есть, единый источник истины — схемы), r* → `abstracts`
  с θ/Q/причиной останова в `keywords_config`. Схему БД не трогаем до появления
  схемы портала.
- **Заглушки** (бриф §9): `DummyGenerator` (фиксированные ответы) и
  `DummyTSMClient` (детерминированная имитация `/diagnose`) — проверка логики
  цикла без GPU и без поднятого TSM.

## Фазы (бриф §10) — все выполнены

Ф0 каркас+контракт ✓ → Ф1 интерфейс генератора ✓ (+Ф1.5 бэкенд Ollama) → Ф2 шаблон
и реестры ✓ → Ф3 политика и цикл ✓ → Ф4 пресеты E1–E5 ✓ → Ф5 API целиком ✓ →
Ф6 web ✓ → Ф7 Docker/демо ✓.
