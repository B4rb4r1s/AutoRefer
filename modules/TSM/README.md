# TSM — диагностическая оценка качества рефератов

Самостоятельный сервис диагностической оценки качества машинных рефератов.
**Владеет всей математикой и данными методики оценки**: на входе — два текста
(оригинал и реферат), на выходе — диагноз (z-отклонения, класс c1…c7, метрика Q).
KGS не знает слов «ROUGE»/«BERTScore» — шлёт два текста, получает класс и Q.

Принцип: **чем проще, тем лучше**. Всё логическое ядро — в одном файле
(`src/q_kernel.py`); и API, и дашборд зовут только его.

> **Статус: Ф0 (каркас + контракт).** `/health` и `/profiles` рабочие; `/diagnose`,
> `/diagnose/from-metrics`, `/calibrate` возвращают `501` до реализации ядра
> (Ф1), метрик (Ф2) и калибровки (Ф3). См. `CHANGELOG.md`.

## Структура

```
src/
  q_kernel.py    # ядро: штраф, пороги, классификация, Q   (СКЕЛЕТ → Ф1)
  metrics.py     # ROUGE-L, BERTScore, сжатие              (СКЕЛЕТ → Ф2)
  calibration.py # 3σ, нормальность, k-fold, бутстрэп       (СКЕЛЕТ → Ф3)
  profile.py     # схема профиля §4, load/save, fail-fast   (реализовано)
  db.py          # запись метрик в общую БД по DB_DSN       (реализовано)
  api.py         # FastAPI-эндпоинты                        (реализовано)
  config.py      # значения по умолчанию                    (реализовано)
scripts/export_openapi.py  # выгрузка openapi.json в docs/api/
tests/test_contracts.py    # контрактные тесты Ф0 (без torch)
profiles/        # JSON-хранилище профилей (runtime, gitignored)
Dockerfile, docker-compose.yaml  # автономный стенд TSM + одноразовый postgres
```

## Контракт API (бриф §5)

| Метод | Путь | Вход | Выход |
|------|------|------|-------|
| POST | `/diagnose` | `original_text, summary_text, profile_id, [publication_id, abstract_id]` | `z{lex,sem,comp}, class, q, [metrics]` |
| POST | `/diagnose/from-metrics` | `s_lex, s_sem, s_comp, profile_id` | `z, class, q` |
| POST | `/calibrate` | `source, [tag, models], h_sem, h_comp, beta, alpha, [encoder, label]` | `profile_id, …` |
| GET  | `/profiles` · `/profiles/{id}` | — | перечень / полный профиль |
| GET  | `/health` | — | `status, profiles_count, db` |

`publication_id`+`abstract_id` — **необязательны и только вместе**: переданы оба →
метрики пишутся в `similarity_metrics`; нет → диагноз считается в памяти и
возвращается в ответе (поле `metrics`), без записи.

Swagger — `/docs`; экспорт схемы — `python scripts/export_openapi.py` → `docs/api/tsm.openapi.json`.

## Запуск

**Локально (dev, CPU):**
```bash
pip install -r requirements.txt
uvicorn src.api:app --reload --port 8020      # из каталога modules/TSM
```

**Автономный стенд (Docker, свой одноразовый postgres):**
```bash
docker compose up --build                      # CPU-демо
BERTSCORE_DEVICE=cuda docker compose up --build  # сервер с GPU-образом
```
Поднимает `tsm` (:8020) и `tsm-db` (postgres). **Живую исследовательскую БД не трогает.**

Семантическая метрика (BERTScore) требует torch — собрать образ с
`--build-arg WITH_BERTSCORE=1` (по умолчанию выключено, образ лёгкий). Для GPU —
задать `--build-arg TORCH_INDEX_URL=<CUDA-индекс PyTorch>`.

**Контрактные тесты (pytest не нужен):**
```bash
python tests/test_contracts.py
```

## Важные заметки

- **Безопасность БД.** `src/db.py` открывает соединение **строго по `DB_DSN`** и
  НЕ переиспользует `data/db.py` (там `conn` сначала пробует живую удалённую БД
  `10.36.60.78`). Так TSM не может случайно записать в живую исследовательскую БД.
  Имена метрик — действующая конвенция: `ROUGE-L-P`, `BERTScore-F1`,
  `compression_ratio_chars`; `comparison_type` — `text_vs_machine` (ОТ–СР) и
  `text_vs_author` (ОТ–АР).
- **Энкодер BERTScore.** Канон по умолчанию — `ai-forever/ruRoberta-large`; для
  CPU/демо в compose выставлен `cointegrated/rubert-tiny2`. Имя энкодера пишется
  в профиль и проверяется при загрузке (fail-fast, §4).
- **Профили** — JSON-файлы в `profiles/`; полнота метрической конвенции
  обязательна, иначе профиль отвергается при загрузке.

## Фазы (бриф §8)

Ф0 каркас+контракт **(сейчас)** → Ф1 ядро `q_kernel` → Ф2 метрики → Ф3 калибровка
→ Ф4 API целиком → Ф5 интеграция дашборда → Ф6 Docker/демо.
