# KGS — итерационное реферирование локальной LLM

Самостоятельный сервис итерационного реферирования научных текстов локальной
языковой моделью с диагностической обратной связью. **KGS отвечает только за
реферирование и работу с моделью.** Вся математика метрики и калибровки — в
**TSM**; KGS зовёт TSM `/diagnose` и использует класс c1…c7, метрику Q и
z-отклонения как сигнал для корректирующей политики. Ключевые термины `K` всегда
передаёт **portal** (KGS не зовёт KWE напрямую).

Принцип: **чем проще, тем лучше** — один цикл на все режимы, один клиент метрики
(TSM), минимум полей в API, синхронные вызовы.

> **Статус: Ф0 (каркас + контракт, Gate).** `/health`, `/models`, `/registries`
> рабочие; `/summarize`, `/iterate`, `/load_model` возвращают `501` до Ф1–Ф5.
> Схемы, Swagger (`/docs`) и `openapi.json` — рабочие. См. `CHANGELOG.md`.

## Структура

```
src/
  config.py       # настройки: модель, устройство, θ-области Θ, T_max, декодирование,
                  #   TSM_URL, DB_DSN, порт 8010                          (реализовано)
  schemas.py      # pydantic-контракт /summarize, /iterate, /models, ...  (реализовано)
  registries.py   # реестры инструкций (6) и форматов (6) — ресурсы       (реализовано)
  tsm_client.py   # клиент TSM /diagnose + DummyTSMClient                 (реализовано)
  generator.py    # интерфейс генератора + DummyGenerator; Transformers   (СКЕЛЕТ → Ф1)
  prompt.py       # шаблон T(d,K,θ), чат-шаблон, ревизия (E5)             (СКЕЛЕТ → Ф2)
  policy.py       # π (класс→действие) + clamp в Θ; адаптивная политика    (clamp — Ф0; π — Ф3)
  loop.py         # цикл, условия останова, best-so-far, траектория       (СКЕЛЕТ → Ф3)
  modes.py        # пресеты E1–E5 поверх трёх флагов                      (resolve_flags — Ф0; полное — Ф4)
  db.py           # запись r* в abstracts (DSN-strict) + JSON-экспорт H   (реализовано)
  api.py          # FastAPI-эндпоинты                                     (реализовано)
scripts/export_openapi.py   # выгрузка openapi.json в docs/api/
tests/test_contracts.py     # контрактные тесты Ф0 (без torch)
web/            # минимальный демо-интерфейс                              (Ф6)
runs/           # JSON-экспорт траекторий (runtime)
Dockerfile, docker-compose.yaml   # автономный стенд KGS; TSM — снаружи (TSM_URL)
```

## Контракт API (бриф §6)

| Метод | Путь | Вход | Выход |
|------|------|------|-------|
| POST | `/summarize` | `original_text, keywords, profile_id, [theta, model, publication_id]` | `summary, class, q, z, model, [abstract_id]` |
| POST | `/iterate` | `original_text, keywords, profile_id, [mode E1–E5 \| use_keywords/use_feedback/revise, theta0, t_max, model, publication_id]` | `best_summary (r*), best_q (Q*), stop_reason, trajectory (H), resolved, model, [abstract_id, trajectory_file]` |
| GET  | `/models` · POST `/load_model` | — / `model` | перечень / загрузка модели |
| GET  | `/registries` | — | id инструкций (6) и форматов (6) |
| GET  | `/health` | — | `status, model, dummy, tsm_url, db` |

**Режимы E1–E5 — пресеты поверх трёх флагов** (`use_keywords`, `use_feedback`,
`revise`); флаги можно задавать вручную, явные значения перекрывают пресет
(`modes.resolve_flags`). Стартовый θ=(k,f,ι,τ,s) и выбор модели — тоже вручную.

**θ = (k, f, ι, τ, s)** (бриф §2): `k∈[5,30]` (15), `f`/`ι` из реестров (6/6),
`τ∈[0.1,0.9]` (0.3), `s` — коридор `[0.5·s₀, 2·s₀]≥50`, `s₀=150`. Границы держит
`policy.clamp_theta`.

Swagger — `/docs`; экспорт схемы — `python scripts/export_openapi.py` →
`docs/api/kgs.openapi.json`.

## Запуск

**Локально (dev, лёгкий, dummy без модели/TSM):**
```bash
pip install -r requirements.txt
KGS_DUMMY=true KGS_TSM_DUMMY=true uvicorn src.api:app --reload --port 8010   # из modules/KGS
```

**Автономный стенд (Docker; TSM — снаружи):**
```bash
TSM_URL=http://host.docker.internal:8020 docker compose up --build
```
Поднимает только `kgs` (:8010). TSM должен быть запущен отдельно; адрес — `TSM_URL`.

Реальный генератор (Transformers/GPU) — Ф1: собрать образ с
`--build-arg WITH_GENERATOR=1` (и CUDA-индексом torch через `TORCH_INDEX_URL`),
включить секцию `deploy` в compose. По умолчанию образ лёгкий.

**Контрактные тесты (pytest не нужен):**
```bash
python tests/test_contracts.py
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

## Фазы (бриф §10)

Ф0 каркас+контракт **(сейчас)** → Ф1 интерфейс генератора → Ф2 шаблон и реестры
→ Ф3 политика и цикл → Ф4 пресеты E1–E5 → Ф5 API целиком → Ф6 web → Ф7 Docker/демо.
